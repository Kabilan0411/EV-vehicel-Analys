"""Data cleaning, panel balancing and outlier diagnostics for EV sales."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import Paths, get_logger

log = get_logger(__name__)


def missing_value_report(df: pd.DataFrame, only_missing: bool = True) -> pd.DataFrame:
    """Missing count and percentage per column."""
    miss = df.isna().sum()
    rep = pd.DataFrame({"column": miss.index, "missing": miss.values})
    rep["missing_pct"] = (rep["missing"] / max(len(df), 1) * 100).round(3)
    if only_missing:
        rep = rep[rep["missing"] > 0]
    return rep.sort_values("missing", ascending=False).reset_index(drop=True)


def iqr_outliers(s: pd.Series, k: float = 1.5) -> tuple[pd.Series, float, float]:
    """Boolean outlier mask using the Tukey IQR rule, plus (lower, upper) fences."""
    s = pd.Series(s, dtype=float)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    return (s < lower) | (s > upper), float(lower), float(upper)


def series_outlier_summary(panel: pd.DataFrame, k: float = 3.0) -> pd.DataFrame:
    """Per (State, Vehicle_Class) series: months above the Q3 + k*IQR fence."""
    rows = []
    for sid, g in panel.groupby("series_id", observed=True):
        vals = g["units"].to_numpy(dtype=float)
        if vals.sum() <= 0:
            continue
        q1, q3 = np.percentile(vals, [25, 75])
        upper = max(q3 + k * (q3 - q1), 1.0)
        n_out = int((vals > upper).sum())
        rows.append({
            "series_id": str(sid),
            "state": str(g["state"].iloc[0]),
            "region": str(g["region"].iloc[0]),
            "vehicle_class": str(g["vehicle_class"].iloc[0]),
            "vehicle_category": str(g["vehicle_category"].iloc[0]),
            "upper_fence": round(float(upper), 2),
            "n_outlier_months": n_out,
            "outlier_pct": round(n_out / max(len(vals), 1) * 100, 2),
            "max_monthly_units": int(vals.max()),
            "zero_share_pct": round(float((vals == 0).mean() * 100), 1),
        })
    if not rows:
        return pd.DataFrame(columns=[
            "series_id", "state", "region", "vehicle_class", "vehicle_category",
            "upper_fence", "n_outlier_months", "outlier_pct", "max_monthly_units", "zero_share_pct",
        ])
    return pd.DataFrame(rows).sort_values("n_outlier_months", ascending=False).reset_index(drop=True)


def run_cleaning(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw EV rows and build a complete balanced monthly panel.

    Steps:
    1. Audit missing values and duplicate (date, state, vehicle_class) keys.
    2. Aggregate any duplicate keys by summing EV units; fill NaN/negative units with 0.
    3. Reindex onto the complete monthly grid (all months x all series) so lags and
       rolling windows never skip missing months.
    """
    report: dict = {"steps": []}
    report["missing_before"] = missing_value_report(raw_df).to_dict("records")

    df = raw_df.copy()
    missing_units = int(df["units"].isna().sum())
    neg_units = int((df["units"].fillna(0) < 0).sum())
    dup_keys = int(df.duplicated(subset=["date", "state", "vehicle_class"]).sum())

    df["units"] = np.clip(df["units"].fillna(0.0), 0.0, None)
    if dup_keys:
        df = (
            df.groupby(
                ["date", "year", "month", "month_name", "series_id", "state", "region",
                 "vehicle_class", "vehicle_category", "vehicle_type"],
                as_index=False,
            )["units"].sum()
        )
    report["duplicates_merged"] = dup_keys
    report["missing_units_zeroed"] = missing_units
    report["negative_units_clipped"] = neg_units
    report["steps"].append(
        f"Checked {len(raw_df):,} raw rows: merged {dup_keys} duplicate keys, "
        f"zeroed {missing_units} missing units, clipped {neg_units} negative values."
    )

    all_months = pd.date_range(df["date"].min(), df["date"].max(), freq="MS")
    meta = (
        df[["series_id", "state", "region", "vehicle_class", "vehicle_category", "vehicle_type"]]
        .drop_duplicates("series_id")
        .sort_values("series_id")
        .reset_index(drop=True)
    )
    grid = meta.assign(_k=1).merge(pd.DataFrame({"date": all_months, "_k": 1}), on="_k").drop(columns="_k")
    panel = grid.merge(df[["series_id", "date", "units"]], on=["series_id", "date"], how="left")
    sparse_filled = int(panel["units"].isna().sum())
    panel["units"] = panel["units"].fillna(0).round().astype("int32")
    panel["year"] = panel["date"].dt.year.astype("int16")
    panel["month"] = panel["date"].dt.month.astype("int8")
    panel["quarter"] = panel["date"].dt.quarter.astype("int8")
    panel["month_name"] = panel["date"].dt.strftime("%b").str.lower()

    # Sequential 1-based month index for chronological splits & lag verification
    month_map = {d: i + 1 for i, d in enumerate(all_months)}
    panel["m_num"] = panel["date"].map(month_map).astype("int16")
    panel = panel.sort_values(["series_id", "date"]).reset_index(drop=True)

    report["n_months_grid"] = int(len(all_months))
    report["n_series_total"] = int(len(meta))
    report["sparse_months_filled_with_zero"] = sparse_filled
    report["total_units_after_cleaning"] = int(panel["units"].sum())
    report["steps"].append(
        f"Balanced monthly grid across {len(all_months)} months x {len(meta):,} series; "
        f"filled {sparse_filled:,} absent state-class-month cells with 0."
    )
    return panel, report


def save_clean_data(paths: Paths, panel: pd.DataFrame, report: dict) -> None:
    paths.processed.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(paths.processed / "ev_panel_clean.parquet", index=False)
    (paths.processed / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    log.info("Saved cleaned EV panel (%d rows) to %s", len(panel), paths.processed)
