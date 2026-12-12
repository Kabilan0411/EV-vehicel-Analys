"""Vehicle Category, Type & Class Analytics page."""
from __future__ import annotations

import streamlit as st

from dashboard import common as C
from src.visualization import bar_chart


def render() -> None:
    C.hero_header(
        "Vehicle Category & Class Analytics",
        "Multi-year category evolution, vehicle type mix, and top-performing classes.",
        badge="SEGMENT INTELLIGENCE",
        icon_name="car",
        image_file="ev_scooter.webp",
    )
    if not C.core_ready():
        return C.missing_notice("vehicle analytics")

    cat_yr = C.load("agg_category_year.parquet")
    series = C.load("agg_series.parquet")

    C.section_header("Segment Filters", icon_name="sliders-horizontal")
    c_f1, c_f2 = st.columns(2)
    with c_f1:
        cats = C.multiselect_filter("Vehicle Category", series["vehicle_category"], "vh_cat")
    with c_f2:
        types = C.multiselect_filter("Vehicle Type", C.apply_filter(series, "vehicle_category", cats)["vehicle_type"], "vh_type")

    f_yr = C.apply_filter(C.apply_filter(cat_yr, "vehicle_category", cats), "vehicle_type", types)
    f_ser = C.apply_filter(C.apply_filter(series, "vehicle_category", cats), "vehicle_type", types)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            yr_cat = f_yr.groupby(["year", "vehicle_category"], as_index=False, observed=True)["units"].sum()
            st.plotly_chart(
                bar_chart(yr_cat, "year", "units", "Yearly EV Sales by Vehicle Category", "Year", "EV Units",
                          color="vehicle_category", barmode="stack"),
                width="stretch",
            )
    with c2:
        with st.container(border=True):
            by_type = (
                f_ser.groupby("vehicle_type", as_index=False, observed=True)["total_units"]
                .sum()
                .sort_values("total_units", ascending=True)
            )
            st.plotly_chart(
                bar_chart(by_type, "total_units", "vehicle_type", "EV Sales by Vehicle Type",
                          "EV Units", "Vehicle Type", orientation="h"),
                width="stretch",
            )

    top_classes = (
        f_ser.groupby(["vehicle_class", "vehicle_category"], as_index=False, observed=True)["total_units"]
        .sum()
        .sort_values("total_units", ascending=False)
        .head(15)
        .sort_values("total_units", ascending=True)
    )
    with st.container(border=True):
        st.plotly_chart(
            bar_chart(top_classes, "total_units", "vehicle_class", "Top 15 Vehicle Classes",
                      "Total EV Units", "Vehicle Class", color="vehicle_category", orientation="h", height=520),
            width="stretch",
        )

    C.section_header("Top (State, Vehicle Class) Series", icon_name="layers", color="#007BFF")
    st.dataframe(f_ser.head(100), hide_index=True, width="stretch")
    C.csv_download(f_ser, "Download Series Summary CSV", "ev_series_summary.csv", "vh_dl")
