"""EV demand-risk scoring, ABC segmentation and optional capacity allocation planning."""
from __future__ import annotations

import numpy as np
import pandas as pd

DISCLAIMER = (
    "Demand-risk flags compare the 6-month ML forecast against the recent 6-month run rate. "
    "Because the dataset reports sales registrations only (no OEM inventory or factory capacity), "
    "supply allocation targets are generated only when you supply capacity and lead-time inputs."
)

SURGE_THRESHOLD = 25.0
DROP_THRESHOLD = -25.0
VOLATILITY_CV = 1.2
MIN_MONTHLY_UNITS = 2.0
GROUP = ["series_id", "state", "region", "vehicle_category", "vehicle_type", "vehicle_class"]


def demand_features(observed: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """Recent 6m vs prior 6m and 12m volatility per EV series."""
    if observed.empty:
        raise ValueError("No observed rows supplied")
    last_m = int(observed["m_num"].max())
    recent = observed[observed["m_num"] > last_m - window]
    prior = observed[(observed["m_num"] > last_m - 2 * window) & (observed["m_num"] <= last_m - window)]
    twelve = observed[observed["m_num"] > last_m - 2 * window]

    base = observed[GROUP].drop_duplicates("series_id").set_index("series_id")
    f = base.copy()
    f["recent_mean_6m"] = recent.groupby("series_id", observed=True)["units"].mean()
    f["prior_mean_6m"] = prior.groupby("series_id", observed=True)["units"].mean()
    f["std_12m"] = twelve.groupby("series_id", observed=True)["units"].std()
    f["mean_12m"] = twelve.groupby("series_id", observed=True)["units"].mean()
    f["zero_share_12m"] = twelve.groupby("series_id", observed=True)["units"].apply(lambda s: float((s == 0).mean()))
    f["total_units_12m"] = twelve.groupby("series_id", observed=True)["units"].sum()
    f["cv_12m"] = f["std_12m"] / f["mean_12m"].replace(0, np.nan)
    f["recent_trend_pct"] = np.where(
        f["prior_mean_6m"] > 0, (f["recent_mean_6m"] / f["prior_mean_6m"] - 1) * 100, np.nan
    )
    return f.reset_index()


def abc_classes(units: pd.Series) -> pd.Series:
    """Pareto ABC: A = top 80% of EV units, B = next 15%, C = remaining 5%."""
    order = units.sort_values(ascending=False)
    total = order.sum()
    if total <= 0:
        return pd.Series("C", index=units.index)
    cum = order.cumsum() / total
    cls = np.where(cum <= 0.80, "A", np.where(cum <= 0.95, "B", "C"))
    cls[0] = "A"
    return pd.Series(cls, index=order.index).reindex(units.index)


def classify(row: pd.Series) -> tuple[str, str]:
    m = row["recent_mean_6m"]
    if not m >= MIN_MONTHLY_UNITS:
        return "Low volume", "Fewer than 2 units/month recently; % swings are noisy."
    ch = row["forecast_change_pct"]
    if ch == ch and ch >= SURGE_THRESHOLD:
        return "Demand surge - supply expansion alert", f"6m forecast is {ch:+.0f}% vs recent 6m average."
    if ch == ch and ch <= DROP_THRESHOLD:
        return "Demand slowdown - inventory caution", f"6m forecast is {ch:+.0f}% vs recent 6m average."
    if row["cv_12m"] == row["cv_12m"] and row["cv_12m"] >= VOLATILITY_CV:
        return "Volatile demand - buffer stock advised", f"Monthly CV is {row['cv_12m']:.2f} (erratic)."
    return "Stable growth", "Forecast stays within +/-25% of recent 6m run rate."


def build_demand_risk(observed: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """Combine recent EV volume statistics with 3m and 6m forecasts."""
    feats = demand_features(observed)
    fc6 = (
        forecast.groupby("series_id", observed=True)
        .agg(forecast_mean_12m=("forecast", "mean"), forecast_total_12m=("forecast", "sum"))
        .reset_index()
    )
    fc3 = (
        forecast[forecast["horizon_month"] <= 3]
        .groupby("series_id", observed=True)["forecast"]
        .mean()
        .rename("forecast_mean_6m")
        .reset_index()
    )
    for df in (feats, fc6, fc3):
        df["series_id"] = df["series_id"].astype(str)
    out = feats.merge(fc6, on="series_id", how="left").merge(fc3, on="series_id", how="left")
    out["forecast_change_pct"] = np.where(
        out["recent_mean_6m"] > 0, (out["forecast_mean_12m"] / out["recent_mean_6m"] - 1) * 100, np.nan
    )
    out["abc_class"] = abc_classes(out["total_units_12m"]).to_numpy()
    out["demand_tier"] = out["abc_class"].map({"A": "High", "B": "Medium", "C": "Low"})
    out["trend_label"] = np.select(
        [~(out["recent_mean_6m"] >= MIN_MONTHLY_UNITS), out["recent_trend_pct"] >= 20, out["recent_trend_pct"] <= -20],
        ["Insufficient volume", "Accelerating", "Slowing"],
        default="Stable",
    )
    flags = out.apply(classify, axis=1, result_type="expand")
    out["risk_flag"], out["risk_note"] = flags[0], flags[1]
    out["risk_score"] = (
        out["forecast_change_pct"].abs().fillna(0) * np.log1p(out["recent_mean_6m"].fillna(0))
    ).round(2)
    for c in GROUP:
        out[c] = out[c].astype(str)
    return out.sort_values("risk_score", ascending=False).reset_index(drop=True)


REQUIRED_CAPACITY_COLS = ["state", "vehicle_class", "allocated_units", "lead_time_months"]


def allocation_plan(risk: pd.DataFrame, capacity_df: pd.DataFrame, review_months: int = 3,
                    service_z: float = 1.65) -> pd.DataFrame:
    """Compute recommended EV unit allocation using user-supplied stock/capacity & lead times."""
    if review_months < 0:
        raise ValueError("review_months must be >= 0")
    missing = [c for c in REQUIRED_CAPACITY_COLS if c not in capacity_df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Required: {REQUIRED_CAPACITY_COLS}")
    cap = capacity_df.copy()
    for c in ["allocated_units", "lead_time_months"] + (["safety_stock"] if "safety_stock" in cap.columns else []):
        cap[c] = pd.to_numeric(cap[c], errors="coerce")
    bad = cap[["allocated_units", "lead_time_months"]].isna().any(axis=1) | (cap["allocated_units"] < 0) | (cap["lead_time_months"] <= 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows have invalid allocated_units or lead_time_months")
    cap["state"] = cap["state"].astype(str)
    cap["vehicle_class"] = cap["vehicle_class"].astype(str)
    cap = cap.drop_duplicates(["state", "vehicle_class"], keep="last")

    m = risk.merge(cap, on=["state", "vehicle_class"], how="inner")
    if m.empty:
        raise ValueError("No rows matched the modelled (state, vehicle_class) EV series.")
    daily_or_monthly = m["forecast_mean_12m"].fillna(0.0)
    if "safety_stock" not in m.columns or m["safety_stock"].isna().any():
        calc = service_z * m["std_12m"].fillna(0.0) * np.sqrt(m["lead_time_months"])
        m["safety_stock"] = m["safety_stock"].fillna(calc) if "safety_stock" in m.columns else calc
    m["months_of_cover"] = np.where(daily_or_monthly > 0, m["allocated_units"] / daily_or_monthly, np.inf)
    m["reorder_point"] = daily_or_monthly * m["lead_time_months"] + m["safety_stock"]
    m["recommended_allocation"] = np.maximum(
        0.0, m["reorder_point"] + daily_or_monthly * review_months - m["allocated_units"]
    )
    m["action"] = np.where(
        m["recommended_allocation"] > 0, "Increase allocation",
        np.where(m["months_of_cover"] > m["lead_time_months"] + review_months + 3, "Excess allocation", "Sufficient"),
    )
    cols = [
        "state", "vehicle_class", "vehicle_category", "abc_class", "allocated_units",
        "forecast_mean_12m", "months_of_cover", "safety_stock", "reorder_point", "recommended_allocation", "action",
    ]
    return m[cols].sort_values("recommended_allocation", ascending=False).reset_index(drop=True)
