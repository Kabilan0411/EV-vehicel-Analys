"""Explainable AI (SHAP) page."""
from __future__ import annotations

import streamlit as st

from dashboard import common as C
from src.config import get_paths
from src.visualization import bar_chart, scatter_chart


def render() -> None:
    C.hero_header(
        "Explainable AI (SHAP Drivers)",
        "Feature attribution magnitudes, directional correlation, and validation sample dependence plots.",
        badge="MODEL EXPLAINABILITY",
        icon_name="sparkles",
        image_file="texture_carbon.webp",
    )
    imp = C.load("shap_importance.csv")
    sample = C.load("shap_sample.parquet")
    if imp is None:
        return C.missing_notice("SHAP explainability")

    model_txt = (
        C.processed_path("shap_model.txt").read_text().strip()
        if C.processed_path("shap_model.txt").is_file()
        else "Tree model"
    )
    C.note(
        f"SHAP TreeExplainer evaluated on validation rows for **{model_txt}**. SHAP measures model attribution, not causal impact.",
        icon_name="sparkles",
    )

    top = imp.head(18).sort_values("mean_abs_shap", ascending=True)
    with st.container(border=True):
        st.plotly_chart(
            bar_chart(top, "mean_abs_shap", "feature", f"Top Feature Drivers (Mean |SHAP|) — {model_txt}",
                      "Mean |SHAP| impact on predicted EV units", "Feature", color="group", orientation="h", height=520),
            width="stretch",
        )

    if sample is not None and not sample.empty:
        feats = [c for c in imp["feature"].tolist() if f"shap_{c}" in sample.columns]
        if feats:
            C.section_header("Feature Dependence Inspector", icon_name="sliders-horizontal", color="#FFD700")
            chosen = st.selectbox("Inspect feature dependence", feats, index=0, key="sh_feat")
            tmp = sample[[chosen, f"shap_{chosen}"]].rename(columns={chosen: "feature_value", f"shap_{chosen}": "shap_value"})
            with st.container(border=True):
                st.plotly_chart(
                    scatter_chart(tmp, "feature_value", "shap_value", f"SHAP Dependence: {chosen}", chosen, "SHAP Value"),
                    width="stretch",
                )

    paths = get_paths()
    c1, c2 = st.columns(2)
    if (paths.reports / "shap_summary.png").is_file():
        with c1:
            with st.container(border=True):
                st.image(str(paths.reports / "shap_summary.png"), caption="SHAP Beeswarm Summary")
    if (paths.reports / "shap_importance.png").is_file():
        with c2:
            with st.container(border=True):
                st.image(str(paths.reports / "shap_importance.png"), caption="SHAP Feature Importance")

    C.section_header("Feature Dictionary & Attribution Table", icon_name="layers", color="#007BFF")
    st.dataframe(imp, hide_index=True, width="stretch")
