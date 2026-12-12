"""DemandSense AI — Rosso Performance Intelligence (India EV Analytics).

Run: streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from dashboard import (
    bi_sql_hub,
    common,
    demand_risk,
    explainability,
    forecasting,
    model_performance,
    overview,
    setup,
    states,
    statistics,
    vehicles,
)

st.set_page_config(page_title="DemandSense AI — Rosso Performance Intelligence", layout="wide")
common.inject_css()

PAGES = {
    "Executive Overview": overview.render,
    "State & Regional Analytics": states.render,
    "Vehicle Category & Class": vehicles.render,
    "Statistics & Seasonality": statistics.render,
    "6-Month Demand Forecasting": forecasting.render,
    "Demand Risk & Allocation": demand_risk.render,
    "Machine Learning Performance": model_performance.render,
    "Explainable AI (SHAP)": explainability.render,
    "SQL, Excel & Power BI Hub": bi_sql_hub.render,
    "Data Setup": setup.render,
}

with st.sidebar:
    zap_ic = common.icon_svg("zap", size=18, color="#FF2800", stroke_width=2.2)
    st.markdown(
        f'<div class="brand-box">'
        f'<div class="brand-title">{zap_ic}<span>DEMANDSENSE AI</span></div>'
        f'<div class="brand-sub">Rosso Performance Intelligence</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    default = 0 if common.core_ready() else len(PAGES) - 1
    page = st.radio("Navigation", list(PAGES), index=default, key="nav", label_visibility="collapsed")
    st.divider()
    core_ok = common.core_ready()
    ml_ok = common.model_ready()
    ok_ic = common.icon_svg("check-circle-2", size=15, color="#00A86B")
    warn_ic = common.icon_svg("alert-triangle", size=15, color="#FFD700")
    st.markdown(
        f'<div class="status-pill"><span>Data & Statistics</span>'
        f'<span>{ok_ic if core_ok else warn_ic} {"Ready" if core_ok else "Pending"}</span></div>'
        f'<div class="status-pill"><span>ML, SQL & BI Exports</span>'
        f'<span>{ok_ic if ml_ok else warn_ic} {"Live" if ml_ok else "Pending"}</span></div>',
        unsafe_allow_html=True,
    )

PAGES[page]()
