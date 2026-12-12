"""Tests for statistical analysis, forecasting baselines, evaluation metrics, and demand risk."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_cleaning import run_cleaning
from src.data_loader import load_ev_sales
from src.demand_risk import allocation_plan, build_demand_risk
from src.eda import compute_aggregates
from src.forecasting import moving_average_forecast, naive_forecast
from src.model_evaluation import compute_metrics, rmsse_scale
from src.statistical_analysis import build_statistical_report


def test_stats_and_baselines(ev_home):
    panel, _ = run_cleaning(load_ev_sales(ev_home.raw))
    aggs = compute_aggregates(panel)
    rep = build_statistical_report(panel, aggs["monthly_totals"])
    assert rep["monthly_totals_stats"]["count"] == 48
    assert "rho" in rep["spearman_adoption_trend"]
    assert "h_stat" in rep["kruskal_by_vehicle_category"]

    hist = np.arange(1, 25, dtype=float).reshape(1, 24)
    nv = naive_forecast(hist, horizon=12, season=12)
    ma = moving_average_forecast(hist, horizon=6, window=6)
    assert nv.shape == (1, 12) and np.allclose(nv[0], np.arange(13, 25))
    assert ma.shape == (1, 6) and np.allclose(ma[0, 0], np.mean(np.arange(19, 25)))


def test_metrics_and_allocation_plan():
    y_true = np.array([0.0, 10.0, 20.0])
    y_pred = np.array([1.0, 12.0, 18.0])
    sc = pd.Series([10.0], index=["S1"])
    m = compute_metrics(y_true, y_pred, np.array(["S1", "S1", "S1"]), sc)
    assert m["WAPE"] > 0 and 0.6 < m["MAPE_coverage"] < 0.7

    obs = pd.DataFrame({
        "series_id": ["Maharashtra__BUS"] * 12,
        "state": ["Maharashtra"] * 12,
        "region": ["West"] * 12,
        "vehicle_category": ["Bus"] * 12,
        "vehicle_type": ["Bus"] * 12,
        "vehicle_class": ["BUS"] * 12,
        "m_num": list(range(1, 13)),
        "units": [10] * 12,
    })
    fc = pd.DataFrame({
        "series_id": ["Maharashtra__BUS"] * 6,
        "horizon_month": list(range(1, 7)),
        "forecast": [20.0] * 6,
    })
    risk = build_demand_risk(obs, fc)
    assert risk["risk_flag"].iloc[0].startswith("Demand surge")
    cap = pd.DataFrame([{"state": "Maharashtra", "vehicle_class": "BUS", "allocated_units": 5, "lead_time_months": 2}])
    plan = allocation_plan(risk, cap, review_months=3)
    assert plan["recommended_allocation"].iloc[0] > 0
