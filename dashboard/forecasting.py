"""6-Month Demand Forecasting page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import common as C
from src.forecasting import summarize_horizons
from src.visualization import forecast_chart


def render() -> None:
    C.hero_header(
        "6-Month EV Demand Forecasting",
        "Leakage-safe direct ML forecasts across 1, 3, and 6-month planning horizons.",
        badge="PREDICTIVE ANALYTICS",
        icon_name="trending-up",
        image_file="hero_red_ev.webp",
    )
    if not C.model_ready():
        return C.missing_notice("forecasting")

    fc = C.load("forecasts.parquet")
    hist = C.load("series_monthly.parquet")
    summary = C.load_json("run_summary.json") or {}
    fc["date"] = pd.to_datetime(fc["date"])
    hist["date"] = pd.to_datetime(hist["date"])

    C.section_header("Forecast Scope & Filters", icon_name="filter")
    c1, c2, c3, c4 = st.columns(4)
    horizon = c1.select_slider("Forecast horizon (months)", options=[1, 3, 6], value=6, key="fc_h")
    with c2:
        states = C.multiselect_filter("State", fc["state"], "fc_state")
    with c3:
        cats = C.multiselect_filter("Vehicle Category", C.apply_filter(fc, "state", states)["vehicle_category"], "fc_cat")
    with c4:
        vclasses = C.multiselect_filter(
            "Vehicle Class",
            C.apply_filter(C.apply_filter(fc, "state", states), "vehicle_category", cats)["vehicle_class"],
            "fc_cls",
        )

    f_fc = fc[fc["horizon_month"] <= horizon].copy()
    f_hist = hist.copy()
    for col, sel in (("state", states), ("vehicle_category", cats), ("vehicle_class", vclasses)):
        f_fc = C.apply_filter(f_fc, col, sel)
        f_hist = C.apply_filter(f_hist, col, sel)

    if f_fc.empty:
        st.info("No forecast rows match the selected filters.")
        return

    C.note(
        f"Active model: **{fc['model'].iloc[0]}** | Last observed month: **{summary.get('last_observed_date', '')}** | "
        f"Forecasted series: **{f_fc['series_id'].nunique():,}**. Values below are ML projections, not observed registrations.",
        icon_name="trending-up",
    )

    hz = summarize_horizons(fc if not (states or cats or vclasses) else f_fc)
    hz_map = {int(r["horizon_months"]): r["forecast"] for _, r in hz.iterrows()}
    C.kpi_row([
        ("1-Month Forecast", C.fmt_int(hz_map.get(1, 0)), "Next 1 month total", "calendar", "blue"),
        ("3-Month Forecast", C.fmt_int(hz_map.get(3, 0)), "Next 3 months total", "trending-up", "yellow"),
        ("6-Month Forecast", C.fmt_int(hz_map.get(6, 0)), "Next 6 months total", "zap", "red"),
    ])

    a_m = f_hist.groupby("date", as_index=False)["units"].sum().sort_values("date").tail(36)
    f_m = f_fc.groupby("date", as_index=False)["forecast"].sum().sort_values("date")
    with st.container(border=True):
        st.plotly_chart(
            forecast_chart(a_m, f_m, f"Observed EV Sales (Last 36m) vs Next {horizon}-Month Forecast",
                           actual_col="units", ylabel="Monthly EV Units"),
            width="stretch",
        )

    C.section_header("Projected Demand Table", icon_name="download", color="#00A86B")
    tbl = f_fc.sort_values(["forecast", "date"], ascending=[False, True])
    st.dataframe(tbl.head(300), hide_index=True, width="stretch")
    C.csv_download(tbl, "Download Filtered Forecast CSV", "ev_6m_forecasts.csv", "fc_dl")
