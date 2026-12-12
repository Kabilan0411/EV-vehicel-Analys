"""State & Regional Analytics page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import common as C
from src.visualization import bar_chart, heatmap_chart, line_chart


def render() -> None:
    C.hero_header(
        "State & Regional EV Analytics",
        "Regional adoption curves, state-by-category thermal heatmaps, and 12-month YoY momentum.",
        badge="GEOGRAPHIC INTELLIGENCE",
        icon_name="map-pin",
        image_file="ev_charging.webp",
    )
    if not C.core_ready():
        return C.missing_notice("state analytics")

    cube = C.load("agg_state_month.parquet")
    state_agg = C.load("agg_state.parquet")
    cube["date"] = pd.to_datetime(cube["date"])

    C.section_header("Geographic Filters", icon_name="filter")
    c1, c2, c3 = st.columns(3)
    with c1:
        regions = C.multiselect_filter("Region", cube["region"], "st_reg")
    with c2:
        st_list = C.multiselect_filter("State", C.apply_filter(cube, "region", regions)["state"], "st_state")
    with c3:
        cats = C.multiselect_filter("Vehicle Category", cube["vehicle_category"], "st_cat")

    f = C.apply_filter(C.apply_filter(C.apply_filter(cube, "region", regions), "state", st_list), "vehicle_category", cats)
    if f.empty:
        st.info("No records match the current filters.")
        return

    by_reg = f.groupby(["date", "region"], as_index=False, observed=True)["units"].sum()
    c_left, c_right = st.columns((1.35, 1))
    with c_left:
        with st.container(border=True):
            st.plotly_chart(
                line_chart(by_reg, "date", "units", "Monthly EV Sales by Region", "Month", "EV Units", color="region"),
                width="stretch",
            )
    with c_right:
        with st.container(border=True):
            reg_tot = f.groupby("region", as_index=False, observed=True)["units"].sum().sort_values("units", ascending=False)
            st.plotly_chart(
                bar_chart(reg_tot, "region", "units", "Cumulative EV Sales by Region", "Region", "EV Units"),
                width="stretch",
            )

    top_states = f.groupby("state", observed=True)["units"].sum().nlargest(15).index
    piv = (
        f[f["state"].isin(top_states)]
        .pivot_table(index="state", columns="vehicle_category", values="units", aggfunc="sum", fill_value=0)
    )
    with st.container(border=True):
        st.plotly_chart(
            heatmap_chart(piv, "Top 15 States x Vehicle Category Heatmap", "Vehicle Category", "State", "EV Units", height=480),
            width="stretch",
        )

    C.section_header("State Scorecard (Market Share & Recent 12m YoY Growth)", icon_name="award", color="#FFD700")
    st_view = C.apply_filter(C.apply_filter(state_agg, "region", regions), "state", st_list)
    st.dataframe(st_view, hide_index=True, width="stretch")
    C.csv_download(st_view, "Download State Scorecard CSV", "state_scorecard.csv", "st_dl")
