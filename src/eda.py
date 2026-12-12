"""Exploratory Data Analysis (EDA) aggregations for India EV sales."""
from __future__ import annotations

import pandas as pd


def compute_aggregates(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute monthly, state, category, vehicle-class, and seasonality tables."""
    p = panel.copy()
    p["date"] = pd.to_datetime(p["date"])

    # 1. Overall monthly totals with MoM / YoY growth and rolling averages
    monthly = (
        p.groupby(["date", "year", "month", "quarter", "month_name", "m_num"], as_index=False)["units"]
        .sum()
        .sort_values("date")
        .reset_index(drop=True)
    )
    monthly["mom_growth_pct"] = (monthly["units"].pct_change(1) * 100).round(2)
    monthly["yoy_growth_pct"] = (monthly["units"].pct_change(12) * 100).round(2)
    monthly["rolling_3m"] = monthly["units"].rolling(3, min_periods=1).mean().round(1)
    monthly["rolling_12m"] = monthly["units"].rolling(12, min_periods=1).mean().round(1)

    # 2. State x Category x Vehicle Type monthly cube (for dashboard filters & Power BI)
    state_cat_month = (
        p.groupby(["date", "year", "month", "quarter", "region", "state", "vehicle_category", "vehicle_type"],
                  as_index=False, observed=True)["units"]
        .sum()
    )

    # 3. Series-level summary
    series_agg = (
        p.groupby(["series_id", "state", "region", "vehicle_class", "vehicle_category", "vehicle_type"],
                  as_index=False, observed=True)
        .agg(
            total_units=("units", "sum"),
            mean_monthly=("units", "mean"),
            median_monthly=("units", "median"),
            std_monthly=("units", "std"),
            max_monthly=("units", "max"),
            active_months=("units", lambda s: int((s > 0).sum())),
            zero_share_pct=("units", lambda s: round(float((s == 0).mean() * 100), 1)),
        )
        .sort_values("total_units", ascending=False)
        .reset_index(drop=True)
    )

    # 4. State ranking & YoY growth (comparing latest 12m vs prior 12m)
    max_m = int(p["m_num"].max())
    recent_12 = p[p["m_num"] > max_m - 12].groupby("state", observed=True)["units"].sum().rename("recent_12m_units")
    prior_12 = (
        p[(p["m_num"] > max_m - 24) & (p["m_num"] <= max_m - 12)]
        .groupby("state", observed=True)["units"]
        .sum()
        .rename("prior_12m_units")
    )
    active_cls = (
        p[p["units"] > 0]
        .groupby("state", observed=True)["vehicle_class"]
        .nunique()
        .rename("active_classes")
    )
    state_agg = (
        p.groupby(["state", "region"], as_index=False, observed=True)["units"]
        .sum()
        .rename(columns={"units": "total_units"})
        .merge(active_cls, on="state", how="left")
        .merge(recent_12, on="state", how="left")
        .merge(prior_12, on="state", how="left")
    )
    state_agg["active_classes"] = state_agg["active_classes"].fillna(0).astype(int)
    state_agg["recent_12m_units"] = state_agg["recent_12m_units"].fillna(0).astype(int)
    state_agg["prior_12m_units"] = state_agg["prior_12m_units"].fillna(0).astype(int)
    prior_f = state_agg["prior_12m_units"].astype(float)
    recent_f = state_agg["recent_12m_units"].astype(float)
    state_agg["yoy_12m_pct"] = (
        ((recent_f / prior_f.where(prior_f > 0)) - 1.0) * 100.0
    ).round(2)
    total_all = max(float(state_agg["total_units"].sum()), 1.0)
    state_agg["share_pct"] = (state_agg["total_units"] / total_all * 100).round(2)
    state_agg = state_agg.sort_values("total_units", ascending=False).reset_index(drop=True)

    # 5. Category & Type yearly breakdown
    cat_year = (
        p.groupby(["year", "vehicle_category", "vehicle_type"], as_index=False, observed=True)["units"]
        .sum()
        .sort_values(["year", "units"], ascending=[True, False])
        .reset_index(drop=True)
    )

    # 6. Calendar-month seasonal index (exclude partial trailing Jan-2024 spike bias? computed across full years + all)
    seasonality = (
        monthly.groupby(["month", "month_name"], as_index=False)["units"]
        .agg(avg_units="mean", median_units="median", total_units="sum")
        .sort_values("month")
        .reset_index(drop=True)
    )
    overall_avg = max(float(seasonality["avg_units"].mean()), 1.0)
    seasonality["seasonal_index"] = (seasonality["avg_units"] / overall_avg).round(3)

    return {
        "monthly_totals": monthly,
        "agg_state_month": state_cat_month,
        "agg_series": series_agg,
        "agg_state": state_agg,
        "agg_category_year": cat_year,
        "monthly_seasonality": seasonality,
    }
