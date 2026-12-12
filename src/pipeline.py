"""End-to-end EV pipeline: validate -> clean -> EDA -> stats -> ML -> SHAP -> forecast -> risk -> SQL/Excel/PowerBI."""
from __future__ import annotations

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import DEFAULT_N_SERIES, FORECAST_MONTHS, RANDOM_STATE, TEST_MONTHS, VAL_MONTHS, Paths, get_logger, get_paths
from src import (
    data_cleaning,
    data_loader,
    demand_risk,
    eda,
    exports,
    feature_engineering as fe,
    forecasting,
    model_evaluation as ev,
    model_training as mt,
    statistical_analysis as sa,
)

log = get_logger(__name__)
BASELINE_NAMES = mt.BASELINES


def stage_data(paths: Paths):
    """Validate, load and clean EV_Dataset.csv; compute EDA & statistical profiles."""
    data_loader.require_dataset(paths.raw)
    t0 = time.time()
    raw_df = data_loader.load_ev_sales(paths.raw)
    panel, report = data_cleaning.run_cleaning(raw_df)
    info = data_loader.dataset_info(panel, raw_df)
    paths.processed.mkdir(parents=True, exist_ok=True)
    data_cleaning.save_clean_data(paths, panel, report)
    (paths.processed / "dataset_info.json").write_text(json.dumps(info, indent=2))

    aggs = eda.compute_aggregates(panel)
    for k, df in aggs.items():
        df.to_parquet(paths.processed / f"{k}.parquet", index=False)

    outliers = data_cleaning.series_outlier_summary(panel)
    outliers.to_parquet(paths.processed / "outlier_summary.parquet", index=False)

    stat_rep = sa.build_statistical_report(panel, aggs["monthly_totals"])
    (paths.processed / "stats_summary.json").write_text(json.dumps(stat_rep, indent=2, default=str))
    log.info("Data, EDA & stats stage finished in %.1fs", time.time() - t0)
    return panel


def _pred_frame(sub: pd.DataFrame, mat: np.ndarray, m_nums: np.ndarray, id_order: list[str],
                rng: tuple[int, int], kind: str) -> np.ndarray:
    start, end = rng
    n_months = end - start + 1
    p = forecasting.baseline_predictions(mat, m_nums, start, n_months, kind)
    row_idx = pd.Index(id_order).get_indexer(sub["series_id"].astype(str))
    col_idx = sub["m_num"].to_numpy() - start
    return p[row_idx, col_idx]


def run_modeling(paths: Paths, panel: pd.DataFrame, n_series: int = DEFAULT_N_SERIES,
                 states: list[str] | None = None, fast: bool = False, with_shap: bool = True) -> dict:
    """Train/compare ML models, run SHAP, forecast 12 months, and score demand risk."""
    t_start = time.time()
    sub = fe.select_series(panel, n_series, states=states)
    log.info("Selected %d active EV series (%d states)", sub["series_id"].nunique(), sub["state"].nunique())
    frame, encoders = fe.build_feature_frame(sub, horizon_months=FORECAST_MONTHS)
    leak = fe.verify_no_leakage(frame)
    log.info("Leakage checks passed: %s", leak)

    last_m = int(sub["m_num"].max())
    split = fe.chronological_split(last_m, VAL_MONTHS, TEST_MONTHS)
    train = fe.make_supervised(frame, split["train"])
    val = fe.make_supervised(frame, split["val"])
    test = fe.make_supervised(frame, split["test"])
    log.info("Rows - train %s, val %s, test %s", f"{len(train):,}", f"{len(val):,}", f"{len(test):,}")
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("A chronological split is empty")

    obs = frame[frame["is_future"] == 0]
    id_order = list(pd.unique(obs["series_id"].astype(str)))
    nm = obs["m_num"].nunique()
    mat = obs["units"].to_numpy(dtype=np.float32).reshape(len(id_order), nm)
    m_nums = np.sort(obs["m_num"].unique())

    metrics, preds_store = [], {}
    fitted, fit_secs = mt.train_models(train, mt.get_models(RANDOM_STATE, fast=fast))

    for split_name, df, rng in [("validation", val, split["val"]), ("test", test, split["test"])]:
        train_end_idx = int(np.searchsorted(m_nums, rng[0]))
        scale = pd.Series(ev.rmsse_scale(mat[:, :train_end_idx]), index=id_order)
        y = df["units"].to_numpy(dtype=float)
        preds = {
            BASELINE_NAMES[0]: _pred_frame(df, mat, m_nums, id_order, rng, "naive"),
            BASELINE_NAMES[1]: _pred_frame(df, mat, m_nums, id_order, rng, "moving_average"),
        }
        for name, model in fitted.items():
            preds[name] = mt.predict_clipped(model, df)
        metrics.append(ev.metrics_table(y, preds, df["series_id"].astype(str).to_numpy(), scale, split_name))
        preds_store[split_name] = preds

    table = pd.concat(metrics, ignore_index=True)
    best = ev.select_best_model(table, "validation", "WAPE", BASELINE_NAMES)
    log.info("Best model on validation WAPE: %s (%.4f); beats baselines: %s",
             best["model"], best["value"], best["beats_baselines"])

    test_out = test[
        ["series_id", "state", "region", "vehicle_category", "vehicle_type", "vehicle_class", "date", "m_num", "units"]
    ].copy().rename(columns={"units": "actual"})
    for name, p in preds_store["test"].items():
        test_out[name] = p.astype(np.float32)
    test_out.drop(columns="m_num").to_parquet(paths.processed / "test_predictions.parquet", index=False)

    if with_shap:
        _explain(paths, fitted, best["model"], val)

    full = fe.make_supervised(frame, (split["train"][0], last_m))
    final_model = mt.get_models(RANDOM_STATE, fast=fast)[best["model"]]
    final_model, _ = mt.train_models(full, {best["model"]: final_model})
    final_model = final_model[best["model"]]
    last_date = pd.to_datetime(obs.loc[obs["m_num"] == last_m, "date"].iloc[0])
    bundle_path = mt.save_bundle(
        paths.models / "best_model.joblib", final_model, best["model"], encoders,
        last_m, last_date.date(), {"selection": best},
    )

    fc = forecasting.forecast_future(mt.load_bundle(bundle_path), frame, last_m)
    fc.to_parquet(paths.processed / "forecasts.parquet", index=False)

    obs_export = obs[
        ["series_id", "state", "region", "vehicle_category", "vehicle_type", "vehicle_class", "m_num", "date", "units"]
    ].copy()
    obs_export.drop(columns="m_num").to_parquet(paths.processed / "series_monthly.parquet", index=False)
    risk = demand_risk.build_demand_risk(obs_export, fc)
    risk.to_parquet(paths.processed / "demand_risk.parquet", index=False)

    table.to_csv(paths.processed / "model_metrics.csv", index=False)
    table.to_csv(paths.reports / "model_metrics.csv", index=False)
    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "n_series": int(sub["series_id"].nunique()),
        "states": sorted(sub["state"].astype(str).unique()),
        "splits_m_num": split,
        "split_dates": {
            k: [
                str(pd.to_datetime(obs.loc[obs["m_num"] == v[0], "date"].iloc[0]).date()),
                str(pd.to_datetime(obs.loc[obs["m_num"] == v[1], "date"].iloc[0]).date()),
            ]
            for k, v in split.items()
        },
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "fit_seconds": fit_secs,
        "best_model": best,
        "leakage_checks": leak,
        "skipped_forecast_rows": int(fc.attrs.get("skipped_rows", 0)),
        "last_observed_date": str(last_date.date()),
        "total_seconds": round(time.time() - t_start, 1),
        "fast_mode": fast,
    }
    (paths.processed / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (paths.reports / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return {"table": table, "best": best, "forecast": fc, "risk": risk, "summary": summary, "frame": frame}


def _explain(paths: Paths, fitted: dict, best_name: str, val: pd.DataFrame, sample_n: int = 1500) -> None:
    """SHAP values + static summary charts for the best tree model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    tree_name = best_name if best_name in mt.TREE_MODELS else \
        next((n for n in ["LightGBM", "XGBoost", "Random Forest"] if n in fitted), None)
    if tree_name is None:
        return
    model = fitted[tree_name]
    X = val[fe.FEATURE_COLS].sample(min(sample_n, len(val)), random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(model)
    sv = np.asarray(explainer.shap_values(X))
    mean_abs = pd.DataFrame({"feature": fe.FEATURE_COLS, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    direction = []
    for j, c in enumerate(fe.FEATURE_COLS):
        x, s = X[c].to_numpy(dtype=float), sv[:, j]
        r = np.corrcoef(x, s)[0, 1] if np.std(x) > 0 and np.std(s) > 0 else np.nan
        direction.append(r)
    mean_abs["value_shap_corr"] = direction
    mean_abs = mean_abs.merge(fe.feature_dictionary(), on="feature", how="left")
    mean_abs.sort_values("mean_abs_shap", ascending=False).to_csv(paths.processed / "shap_importance.csv", index=False)

    sample = X.copy()
    for j, c in enumerate(fe.FEATURE_COLS):
        sample[f"shap_{c}"] = sv[:, j].astype(np.float32)
    sample.reset_index(drop=True).to_parquet(paths.processed / "shap_sample.parquet", index=False)

    plt.figure()
    shap.summary_plot(sv, X, show=False, max_display=18)
    plt.title(f"SHAP summary - {tree_name} (EV validation sample)")
    plt.tight_layout()
    plt.savefig(paths.reports / "shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    plt.figure()
    shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=18)
    plt.title(f"Mean |SHAP| feature importance - {tree_name}")
    plt.tight_layout()
    plt.savefig(paths.reports / "shap_importance.png", dpi=130, bbox_inches="tight")
    plt.close("all")
    (paths.processed / "shap_model.txt").write_text(tree_name)


def run_all(home=None, n_series: int = DEFAULT_N_SERIES, states: list[str] | None = None,
            skip_ml: bool = False, fast: bool = False, with_db: bool = True,
            with_exports: bool = True) -> dict:
    paths = get_paths(home).ensure()
    t0 = time.time()
    panel = stage_data(paths)
    result = {}
    if not skip_ml:
        result = run_modeling(paths, panel, n_series=n_series, states=states, fast=fast)
        if with_exports:
            exports.export_excel_report(paths)
            exports.export_powerbi_bundle(paths)
        if with_db:
            from database.db_connection import load_artifacts_to_db
            load_artifacts_to_db(paths)
    log.info("EV Pipeline finished in %.1fs", time.time() - t0)
    return result
