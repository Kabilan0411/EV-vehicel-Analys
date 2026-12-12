"""Forecast accuracy metrics (MAE, RMSE, WAPE, RMSSE, MAPE on non-zero actuals)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true, y_pred) -> float:
    """Weighted absolute percentage error = sum|e| / sum|y| (robust to zeros)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true).sum()
    return float(np.abs(y_true - y_pred).sum() / denom) if denom > 0 else float("nan")


def mape_nonzero(y_true, y_pred) -> tuple[float, float]:
    """MAPE restricted to rows with y_true > 0, plus the share of rows used.

    Plain MAPE is undefined when actual sales are zero, which is very common in
    retail item-level data, so this value should be read together with its coverage.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = y_true > 0
    if not m.any():
        return float("nan"), 0.0
    return float(np.mean(np.abs(y_true[m] - y_pred[m]) / y_true[m]) * 100), float(m.mean())


def rmsse_scale(train_mat: np.ndarray) -> np.ndarray:
    """Per-series RMSSE denominator: mean squared one-step naive error on the training
    history, starting from the first non-zero sale (as in the M5 competition).
    Series that never sold get NaN."""
    m = np.asarray(train_mat, float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("train_mat must be 2-D with at least two columns")
    diffs = np.diff(m, axis=1) ** 2
    nz = m > 0
    first = nz.argmax(axis=1)
    mask = np.arange(diffs.shape[1])[None, :] >= first[:, None]
    scale = (diffs * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
    scale[~nz.any(axis=1)] = np.nan
    return scale


def rmsse(y_true, y_pred, ids, scale: pd.Series) -> float:
    """Unweighted mean RMSSE across series (series with zero/NaN scale are skipped)."""
    df = pd.DataFrame({"id": np.asarray(ids).astype(str), "se": (np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2})
    mse = df.groupby("id")["se"].mean()
    sc = scale.reindex(mse.index)
    ok = sc.notna() & (sc > 0)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(mse[ok] / sc[ok]).mean())


def compute_metrics(y_true, y_pred, ids=None, scale: pd.Series | None = None) -> dict:
    """All metrics for one prediction set."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.size == 0:
        raise ValueError("No observations to evaluate")
    mape, cov = mape_nonzero(y_true, y_pred)
    out = {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "WAPE": wape(y_true, y_pred),
           "RMSSE": float("nan"), "MAPE_nonzero_%": mape, "MAPE_coverage": cov, "n_rows": int(y_true.size)}
    if ids is not None and scale is not None:
        out["RMSSE"] = rmsse(y_true, y_pred, ids, scale)
    return out


def metrics_table(y_true, preds: dict[str, np.ndarray], ids=None, scale=None, split: str = "validation") -> pd.DataFrame:
    """One row per model for the given split."""
    rows = []
    for name, p in preds.items():
        rows.append({"model": name, "split": split, **compute_metrics(y_true, p, ids, scale)})
    return pd.DataFrame(rows)


def select_best_model(table: pd.DataFrame, split: str = "validation", metric: str = "WAPE",
                      baselines: tuple[str, ...] = ()) -> dict:
    """Pick the learned model with the lowest ``metric`` on ``split``.

    Baselines are excluded from the choice (they cannot be explained with SHAP or
    refit) but are used to report whether the winner actually beats them.
    """
    t = table[table["split"] == split]
    learned = t[~t["model"].isin(baselines)]
    if learned.empty:
        raise ValueError(f"No learned models found for split '{split}'")
    best = learned.sort_values(metric).iloc[0]
    base = t[t["model"].isin(baselines)]
    best_baseline = base[metric].min() if not base.empty else float("nan")
    return {"model": best["model"], "metric": metric, "value": float(best[metric]),
            "best_baseline_value": float(best_baseline),
            "beats_baselines": bool(best[metric] < best_baseline) if best_baseline == best_baseline else None}
