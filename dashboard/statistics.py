"""Statistical & Seasonality Analysis page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import common as C
from src.forecasting import adf_test, decompose_series
from src.visualization import bar_chart, line_chart


def render() -> None:
    C.hero_header(
        "Statistical & Seasonality Analysis",
        "Non-parametric hypothesis testing, Spearman trend verification, ADF stationarity, and monthly seasonality.",
        badge="STATISTICAL RIGOR",
        icon_name="bar-chart-3",
        image_file="ev_interior.webp",
    )
    if not C.core_ready():
        return C.missing_notice("statistical analysis")

    stats_rep = C.load_json("stats_summary.json") or {}
    monthly = C.load("monthly_totals.parquet")
    seasonality = C.load("monthly_seasonality.parquet")
    outliers = C.load("outlier_summary.parquet")

    m_stats = stats_rep.get("monthly_totals_stats", {})
    trend = stats_rep.get("spearman_adoption_trend", {})
    norm = stats_rep.get("normality_monthly_totals", {})
    kw_cat = stats_rep.get("kruskal_by_vehicle_category", {})
    kw_reg = stats_rep.get("kruskal_by_region", {})

    C.kpi_row([
        ("Monthly Median", C.fmt_int(m_stats.get("median", 0)), f"IQR: {C.fmt_int(m_stats.get('iqr', 0))}", "bar-chart-3", "red"),
        ("Monthly Mean", C.fmt_int(m_stats.get("mean", 0)), f"Std: {C.fmt_int(m_stats.get('std', 0))}", "activity", "yellow"),
        ("Spearman Trend rho", f"{trend.get('rho', 0):.3f}", f"{trend.get('direction', '')} (p={trend.get('p_value', 1):.2e})", "trending-up", "blue"),
        ("Skewness / CV", f"{m_stats.get('skewness', 0):.2f}", f"CV: {m_stats.get('cv', 0):.2f} | Normal(5%): {norm.get('is_normal_at_5pct')}", "gauge", "green"),
    ])
    if "monthly_totals_interpretation" in stats_rep:
        C.note(stats_rep["monthly_totals_interpretation"], icon_name="activity")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.plotly_chart(
                bar_chart(seasonality, "month_name", "seasonal_index",
                          "Calendar-Month Seasonality Index (1.0 = Overall Average)", "Month", "Seasonal Index"),
                width="stretch",
            )
    with c2:
        with st.container(border=True):
            C.section_header("Non-Parametric Kruskal-Wallis Tests", icon_name="pie-chart", color="#FFD700")
            st.write(
                f"- **Vehicle Category effect**: H = `{kw_cat.get('h_stat', 0):.2f}`, p = `{kw_cat.get('p_value', 1):.2e}` "
                f"(Significant at 5%: **{kw_cat.get('significant_5pct')}**)"
            )
            if kw_cat.get("groups"):
                st.dataframe(pd.DataFrame(kw_cat["groups"]), hide_index=True, width="stretch")
            st.write(
                f"- **Region effect**: H = `{kw_reg.get('h_stat', 0):.2f}`, p = `{kw_reg.get('p_value', 1):.2e}` "
                f"(Significant at 5%: **{kw_reg.get('significant_5pct')}**)"
            )

    C.section_header("Time-Series Stationarity (ADF) & 12-Month Decomposition", icon_name="calendar", color="#007BFF")
    monthly["date"] = pd.to_datetime(monthly["date"])
    y = monthly.sort_values("date")["units"]
    try:
        adf = adf_test(y)
        st.caption(
            f"ADF test on monthly EV totals: statistic = `{adf['statistic']:.3f}`, "
            f"p = `{adf['p_value']:.4f}`, stationary = **{adf['stationary']}**."
        )
        dec = decompose_series(y, period=12)
        dec["date"] = monthly.sort_values("date")["date"].to_numpy()
        melted = dec.melt(id_vars="date", value_vars=["observed", "trend", "seasonal"], var_name="component", value_name="units")
        with st.container(border=True):
            st.plotly_chart(
                line_chart(melted, "date", "units", "Additive Seasonal Decomposition (12-Month Cycle)", "Month", "EV Units", color="component"),
                width="stretch",
            )
    except Exception as exc:
        st.info(f"Time-series decomposition unavailable: {exc}")

    if outliers is not None and not outliers.empty:
        C.section_header("Tukey IQR Outlier Summary (Top Series with Demand Spikes)", icon_name="alert-triangle", color="#FFD700")
        st.dataframe(outliers.head(50), hide_index=True, width="stretch")
