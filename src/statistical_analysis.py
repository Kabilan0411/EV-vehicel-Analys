"""Descriptive and inferential statistics for EV demand analytics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def describe_series(s: pd.Series) -> dict:
    """Mean, median, mode, variance, std, quartiles, IQR, skewness, kurtosis, CV."""
    s = pd.Series(s).dropna().astype(float)
    if s.empty:
        raise ValueError("Cannot describe an empty series")
    q1, q2, q3 = s.quantile([0.25, 0.5, 0.75])
    mode = s.mode()
    mean = float(s.mean())
    std = float(s.std(ddof=1)) if s.size > 1 else 0.0
    return {
        "count": int(s.size),
        "mean": mean,
        "median": float(s.median()),
        "mode": float(mode.iloc[0]) if not mode.empty else float("nan"),
        "variance": float(s.var(ddof=1)) if s.size > 1 else 0.0,
        "std": std,
        "min": float(s.min()),
        "q1": float(q1),
        "q2": float(q2),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "max": float(s.max()),
        "skewness": float(stats.skew(s)) if s.size > 2 else 0.0,
        "kurtosis": float(stats.kurtosis(s)) if s.size > 3 else 0.0,
        "cv": float(std / mean) if mean and s.size > 1 else float("nan"),
    }


def describe_table(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """One row of descriptive statistics per numeric column."""
    cols = cols or df.select_dtypes("number").columns.tolist()
    return pd.DataFrame({c: describe_series(df[c]) for c in cols}).T


def outlier_summary(s: pd.Series, k: float = 1.5) -> dict:
    """Tukey fences and outlier counts."""
    s = pd.Series(s).dropna().astype(float)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    mask = (s < lo) | (s > hi)
    return {
        "lower_fence": float(lo),
        "upper_fence": float(hi),
        "n_outliers": int(mask.sum()),
        "outlier_pct": float(mask.mean() * 100),
        "k": k,
    }


def correlation_matrix(df: pd.DataFrame, cols: list[str] | None = None, method: str = "pearson") -> pd.DataFrame:
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("method must be pearson, spearman or kendall")
    cols = cols or df.select_dtypes("number").columns.tolist()
    return df[cols].corr(method=method)


def normality_test(s: pd.Series, max_n: int = 5000, seed: int = 42) -> dict:
    """D'Agostino-Pearson normality test on (a sample of) the series."""
    s = pd.Series(s).dropna().astype(float)
    if len(s) < 20:
        raise ValueError("Normality test needs at least 20 observations")
    if len(s) > max_n:
        s = s.sample(max_n, random_state=seed)
    stat, p = stats.normaltest(s)
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "is_normal_at_5pct": bool(p >= 0.05),
        "n": int(len(s)),
    }


def kruskal_group_test(df: pd.DataFrame, group_col: str, value_col: str = "units") -> dict:
    """Non-parametric Kruskal-Wallis H-test across groups plus per-group summary."""
    groups = []
    summaries = []
    for name, g in df.groupby(group_col, observed=True):
        vals = g[value_col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        groups.append(vals)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        summaries.append({
            group_col: str(name),
            "n_obs": int(len(vals)),
            "mean": round(float(vals.mean()), 2),
            "median": round(float(med), 2),
            "iqr": round(float(q3 - q1), 2),
            "total": int(vals.sum()),
        })
    if len(groups) < 2:
        return {"h_stat": float("nan"), "p_value": float("nan"), "significant_5pct": False, "groups": summaries}
    h_stat, p_val = stats.kruskal(*groups)
    return {
        "h_stat": round(float(h_stat), 3),
        "p_value": float(p_val),
        "significant_5pct": bool(p_val < 0.05),
        "groups": sorted(summaries, key=lambda r: r["total"], reverse=True),
    }


def spearman_trend_test(values: pd.Series) -> dict:
    """Spearman rank correlation against time index to test monotonic EV adoption trend."""
    y = pd.Series(values).dropna().to_numpy(dtype=float)
    if len(y) < 6:
        return {"rho": float("nan"), "p_value": float("nan"), "direction": "insufficient data"}
    x = np.arange(len(y), dtype=float)
    rho, p_val = stats.spearmanr(x, y)
    direction = "upward" if rho > 0.2 and p_val < 0.05 else "downward" if rho < -0.2 and p_val < 0.05 else "flat/mixed"
    return {"rho": round(float(rho), 4), "p_value": float(p_val), "direction": direction}


def interpret_description(name: str, d: dict, unit: str = "EV units") -> str:
    """Plain-language statistical reading of a ``describe_series`` result."""
    skew_txt = (
        "right-skewed (high-adoption spikes pull the mean above the median)"
        if d["skewness"] > 0.5
        else "left-skewed" if d["skewness"] < -0.5 else "roughly symmetric"
    )
    cv = d["cv"]
    vol = ("highly variable" if cv > 1 else "moderately variable" if cv > 0.3 else "stable") if cv == cv else "n/a"
    return (
        f"{name}: median is {d['median']:,.1f} {unit} vs mean {d['mean']:,.1f} {unit}; "
        f"IQR spans {d['q1']:,.1f} to {d['q3']:,.1f} (spread {d['iqr']:,.1f}). "
        f"Distribution is {skew_txt} and {vol} (CV {cv:.2f})."
    )


def build_statistical_report(panel: pd.DataFrame, monthly_totals: pd.DataFrame) -> dict:
    """Run descriptive, normality, Kruskal-Wallis, and trend tests for the EV dataset."""
    active_panel = panel[panel["units"] > 0]
    monthly_desc = describe_series(monthly_totals["units"])
    nonzero_desc = describe_series(active_panel["units"]) if not active_panel.empty else describe_series(panel["units"])
    trend = spearman_trend_test(monthly_totals["units"])
    cat_test = kruskal_group_test(panel, "vehicle_category", "units")
    reg_test = kruskal_group_test(panel, "region", "units")
    norm = normality_test(monthly_totals["units"])
    return {
        "monthly_totals_stats": monthly_desc,
        "monthly_totals_interpretation": interpret_description("Monthly India EV Sales", monthly_desc),
        "nonzero_cell_stats": nonzero_desc,
        "normality_monthly_totals": norm,
        "spearman_adoption_trend": trend,
        "kruskal_by_vehicle_category": cat_test,
        "kruskal_by_region": reg_test,
    }
