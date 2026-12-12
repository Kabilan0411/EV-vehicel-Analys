"""ML Model Performance & Backtest page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import common as C
from src.visualization import actual_vs_pred_chart, bar_chart


def render() -> None:
    C.hero_header(
        "Machine Learning Performance",
        "Chronological validation & out-of-sample test benchmarks across ML models and baselines.",
        badge="MODEL BENCHMARKS",
        icon_name="cpu",
        image_file="ev_interior.webp",
    )
    if not C.model_ready():
        return C.missing_notice("model evaluation")

    metrics = C.load("model_metrics.csv")
    preds = C.load("test_predictions.parquet")
    summary = C.load_json("run_summary.json") or {}
    best = summary.get("best_model", {})

    if best:
        C.kpi_row([
            ("Winning Model", str(best.get("model", "")), "Lowest validation WAPE", "award", "red"),
            ("Validation WAPE", f"{best.get('value', 0):.4f}", f"Best baseline: {best.get('best_baseline_value', 0):.4f}", "gauge", "yellow"),
            ("Beats Baselines", str(best.get("beats_baselines")), f"Train rows: {summary.get('rows', {}).get('train', 0):,}", "cpu", "blue"),
            ("Leakage Checks", "PASSED" if all((summary.get("leakage_checks") or {}).values()) else "CHECK",
             "MIN_LAG = 6 months", "check-circle-2", "green"),
        ])

    C.section_header("Validation & Test Benchmarks", icon_name="bar-chart-3")
    st.dataframe(metrics, hide_index=True, width="stretch")

    split_choice = st.radio("Metric chart split", ["validation", "test"], horizontal=True, key="mp_split")
    sub_m = metrics[metrics["split"] == split_choice].sort_values("WAPE", ascending=False)
    with st.container(border=True):
        st.plotly_chart(
            bar_chart(sub_m, "WAPE", "model", f"Model Comparison — {split_choice.title()} WAPE (lower is better)",
                      "WAPE", "Model", orientation="h", height=400),
            width="stretch",
        )

    if preds is not None and not preds.empty:
        preds["date"] = pd.to_datetime(preds["date"])
        C.section_header("Out-of-Sample Test Window: Actual vs Predicted Total EV Sales", icon_name="trending-up", color="#007BFF")
        model_cols = [c for c in preds.columns if c not in {
            "series_id", "state", "region", "vehicle_category", "vehicle_type", "vehicle_class", "date", "actual"
        }]
        agg = preds.groupby("date", as_index=False)[["actual"] + model_cols].sum().sort_values("date")
        chosen = st.multiselect("Models to overlay", model_cols, default=model_cols[:3], key="mp_ov")
        if chosen:
            with st.container(border=True):
                st.plotly_chart(
                    actual_vs_pred_chart(agg, chosen, "Test Split Aggregate: Actual vs Model Predictions", ylabel="Monthly EV Units"),
                    width="stretch",
                )
