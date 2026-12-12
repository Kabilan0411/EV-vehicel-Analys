"""Executive Overview — Rosso Performance Intelligence Command Center."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as C
from src.visualization import PALETTE, bar_chart


def render() -> None:
    if not C.core_ready():
        C.hero_header(
            "India EV Market Command Center",
            "Enterprise EV demand forecasting, statistical intelligence, and regional telemetry.",
            badge="ROSSO PERFORMANCE INTELLIGENCE",
            icon_name="gauge",
            image_file="hero_red_ev.webp",
            compact=False,
        )
        return C.missing_notice("overview")

    info = C.load_json("dataset_info.json") or {}
    monthly = C.load("monthly_totals.parquet")
    states = C.load("agg_state.parquet")
    cat_yr = C.load("agg_category_year.parquet")
    summary = C.load_json("run_summary.json")

    monthly["date"] = pd.to_datetime(monthly["date"])
    top_state = states.iloc[0]
    by_cat = cat_yr.groupby("vehicle_category", as_index=False)["units"].sum().sort_values("units", ascending=False)
    total_cat = max(float(by_cat["units"].sum()), 1.0)
    cat_map = {str(r["vehicle_category"]): int(r["units"]) for _, r in by_cat.iterrows()}
    top_cat = by_cat.iloc[0]
    top_cat_share = top_cat["units"] / total_cat * 100

    C.hero_header(
        "India EV Performance & Demand Command Center",
        f"Real-time analytical telemetry across {info.get('n_series_active', 0):,} active EV vehicle-class series "
        f"in {info.get('n_states', len(states))} Indian states & UTs ({info.get('first_date', '')} to {info.get('last_date', '')}).",
        badge="ROSSO PERFORMANCE INTELLIGENCE • INDIA EV",
        icon_name="gauge",
        image_file="hero_red_ev.webp",
        compact=False,
    )

    best_txt = f"{summary['best_model']['model']} ({summary['best_model']['value']:.3f} WAPE)" if summary else "Not trained"
    C.kpi_row([
        ("Total EV Units Sold", C.fmt_int(info.get("total_units", monthly["units"].sum())),
         f"{info.get('n_months', len(monthly))} monthly periods", "zap", "red"),
        ("States / UTs Covered", str(info.get("n_states", len(states))),
         f"Leader: {top_state['state']} ({top_state['share_pct']:.1f}%)", "map-pin", "yellow"),
        ("Dominant Segment", str(top_cat["vehicle_category"]),
         f"{top_cat_share:.1f}% cumulative share", "car", "blue"),
        ("Active EV Series", C.fmt_int(info.get("n_series_active", 0)),
         f"ML Winner: {best_txt}", "cpu", "green"),
    ])

    C.section_header("Mobility Segment Showcase", icon_name="layers", subtitle="Verified EV fleet categories & telemetry")
    b1, b2, b3, b4 = st.columns(4)
    u_2w = cat_map.get("2-Wheelers", 0)
    u_3w = cat_map.get("3-Wheelers", 0)
    u_4w = cat_map.get("4-Wheelers", 0)
    u_bus = cat_map.get("Bus", 0)
    C.bento_vehicle_card(b1, "ev_scooter.webp", "2-Wheelers", C.fmt_int(u_2w),
                         f"{u_2w / total_cat * 100:.1f}% of national EV volume", "bike")
    C.bento_vehicle_card(b2, "ev_interior.webp", "4-Wheelers", C.fmt_int(u_4w),
                         f"{u_4w / total_cat * 100:.1f}% passenger & fleet 4W share", "car")
    C.bento_vehicle_card(b3, "ev_charging.webp", "3-Wheelers", C.fmt_int(u_3w),
                         f"{u_3w / total_cat * 100:.1f}% commercial & shared mobility", "battery-charging")
    C.bento_vehicle_card(b4, "ev_bus.webp", "Electric Buses", C.fmt_int(u_bus),
                         f"{u_bus / total_cat * 100:.2f}% mass transit electrification", "bus")

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns((1.55, 1))
    with c1:
        with st.container(border=True):
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=monthly["date"], y=monthly["units"], mode="lines", name="Monthly EV Sales",
                line=dict(color="#FF2800", width=2.8), fill="tozeroy", fillcolor="rgba(255,40,0,0.14)",
            ))
            fig.add_trace(go.Scatter(
                x=monthly["date"], y=monthly["rolling_12m"], mode="lines", name="12-Month Rolling Avg",
                line=dict(color="#FFD700", width=2.5, dash="dot"),
            ))
            fig.update_layout(
                title=dict(text="India Monthly EV Adoption Trajectory", x=0.01, xanchor="left", y=0.97, yanchor="top",
                           font=dict(family="Space Grotesk, sans-serif", size=16, color="#F8F9FA")),
                xaxis_title="Month", yaxis_title="EV Units",
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,16,20,0.55)",
                height=440, margin=dict(l=56, r=24, t=88, b=52),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, xanchor="left", font=dict(size=11)),
                hovermode="x unified",
            )
            fig.update_xaxes(automargin=True, showgrid=False)
            fig.update_yaxes(automargin=True, gridcolor="rgba(192,192,192,0.08)")
            st.plotly_chart(fig, width="stretch")

    with c2:
        with st.container(border=True):
            fig_pie = px.pie(
                by_cat, names="vehicle_category", values="units", hole=0.56,
                color_discrete_sequence=PALETTE, title="EV Sales Mix by Vehicle Category",
            )
            fig_pie.update_traces(
                textposition="inside",
                textinfo="percent",
                insidetextorientation="horizontal",
                textfont=dict(size=12, color="#F8F9FA"),
            )
            fig_pie.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif", color="#F8F9FA"),
                title=dict(x=0.01, xanchor="left", y=0.97, yanchor="top",
                           font=dict(family="Space Grotesk, sans-serif", size=16, color="#F8F9FA")),
                height=440, margin=dict(l=20, r=20, t=72, b=64),
                uniformtext_minsize=11, uniformtext_mode="hide",
                showlegend=True,
                legend=dict(orientation="h", yanchor="top", y=-0.04, x=0.5, xanchor="center", font=dict(size=11)),
            )
            st.plotly_chart(fig_pie, width="stretch")

    top12_states = states.head(12).sort_values("total_units", ascending=True)
    with st.container(border=True):
        st.plotly_chart(
            bar_chart(top12_states, "total_units", "state", "Top 12 States by Cumulative EV Sales",
                      "EV Units", "State", color="region", orientation="h", height=470),
            width="stretch",
        )
    C.csv_download(states, "Download State Rankings CSV", "ev_state_rankings.csv", "ov_dl")
