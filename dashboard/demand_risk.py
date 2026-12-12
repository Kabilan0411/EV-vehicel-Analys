"""Demand Risk, ABC Segmentation & Optional Capacity Allocation page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import common as C
from src import demand_risk as dr
from src.visualization import bar_chart, scatter_chart


def render() -> None:
    C.hero_header(
        "EV Demand Risk & Allocation Planner",
        "Pareto ABC tiers, surge/slowdown alerts, and optional supply allocation modeling.",
        badge="RISK & ALLOCATION",
        icon_name="shield-alert",
        image_file="ev_bus.webp",
    )
    if not C.model_ready():
        return C.missing_notice("demand risk")

    risk = C.load("demand_risk.parquet")
    C.note(dr.DISCLAIMER, icon_name="shield-alert")

    C.section_header("Risk Filters", icon_name="filter")
    c1, c2, c3 = st.columns(3)
    with c1:
        states = C.multiselect_filter("State", risk["state"], "dr_st")
    with c2:
        abc = C.multiselect_filter("ABC Class", risk["abc_class"], "dr_abc")
    with c3:
        flags = C.multiselect_filter("Risk Flag", risk["risk_flag"], "dr_flag")

    f = C.apply_filter(C.apply_filter(C.apply_filter(risk, "state", states), "abc_class", abc), "risk_flag", flags)
    surge_n = int(f["risk_flag"].str.startswith("Demand surge").sum())
    slow_n = int(f["risk_flag"].str.startswith("Demand slowdown").sum())
    vol_n = int(f["risk_flag"].str.startswith("Volatile").sum())
    a_n = int((f["abc_class"] == "A").sum())

    C.kpi_row([
        ("Demand Surge Alerts", str(surge_n), "Forecast >= +25% vs 6m avg", "arrow-up-right", "red"),
        ("Slowdown Alerts", str(slow_n), "Forecast <= -25% vs 6m avg", "alert-triangle", "yellow"),
        ("Volatile Segments", str(vol_n), f"CV >= {dr.VOLATILITY_CV}", "activity", "blue"),
        ("ABC Class A Series", str(a_n), "Top 80% of recent 12m volume", "award", "green"),
    ])

    c_l, c_r = st.columns(2)
    with c_l:
        with st.container(border=True):
            cnt = f.groupby(["risk_flag", "abc_class"], as_index=False)["series_id"].count().rename(columns={"series_id": "count"})
            cnt = cnt.sort_values("count", ascending=True)
            st.plotly_chart(bar_chart(cnt, "count", "risk_flag", "Series Count by Risk Flag & ABC Class",
                                      "Series Count", "Risk Flag", color="abc_class", orientation="h", height=440), width="stretch")
    with c_r:
        with st.container(border=True):
            sc = f[f["recent_mean_6m"] >= dr.MIN_MONTHLY_UNITS].copy()
            if not sc.empty:
                st.plotly_chart(
                    scatter_chart(sc, "recent_mean_6m", "forecast_change_pct",
                                  "Forecast Change % vs Recent Monthly Volume", "Recent 6m Monthly Avg", "Forecast Change (%)",
                                  color="risk_flag", hover=["state", "vehicle_class", "abc_class"]),
                    width="stretch",
                )

    C.section_header("Priority Watchlist", icon_name="shield-alert")
    st.dataframe(f.head(200), hide_index=True, width="stretch")
    C.csv_download(f, "Download Demand Risk CSV", "ev_demand_risk.csv", "dr_dl")

    st.divider()
    C.section_header("Optional: Supply / Production Allocation Planner", icon_name="sliders-horizontal", color="#00A86B")
    st.caption("Upload a CSV with columns: `state, vehicle_class, allocated_units, lead_time_months` (optional: `safety_stock`).")
    tmpl = risk[["state", "vehicle_class"]].head(10).copy()
    tmpl["allocated_units"] = (risk["recent_mean_6m"].head(10).fillna(10) * 2).round(0).astype(int)
    tmpl["lead_time_months"] = 2
    C.csv_download(tmpl, "Download Sample Allocation Template CSV", "allocation_template.csv", "dr_tmpl")

    up = st.file_uploader("Upload capacity/allocation CSV", type="csv", key="dr_up")
    rev_m = st.slider("Review cycle (months)", 1, 6, 3, key="dr_rev")
    if up is not None:
        try:
            plan = dr.allocation_plan(risk, pd.read_csv(up), review_months=rev_m)
            st.dataframe(plan, hide_index=True, width="stretch")
            C.csv_download(plan, "Download Allocation Plan CSV", "ev_allocation_plan.csv", "dr_plan_dl")
        except Exception as exc:
            st.error(str(exc))
