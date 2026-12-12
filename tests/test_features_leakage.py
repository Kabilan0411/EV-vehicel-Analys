"""Tests for monthly leakage-safe feature engineering and leakage verification."""
from __future__ import annotations

import pytest

from src.data_cleaning import run_cleaning
from src.data_loader import load_ev_sales
from src.feature_engineering import MIN_LAG, build_feature_frame, chronological_split, make_supervised, select_series, verify_no_leakage


def test_no_leakage_and_future_sensitivity(ev_home):
    panel, _ = run_cleaning(load_ev_sales(ev_home.raw))
    sub = select_series(panel, n_series=6)
    frame, _ = build_feature_frame(sub, horizon_months=6)
    res = verify_no_leakage(frame)
    assert all(res.values())
    assert MIN_LAG == 6

    # Altering month m=30 must not change features for any month < 30 + MIN_LAG
    sub_mod = sub.copy()
    sub_mod.loc[sub_mod["m_num"] == 30, "units"] += 9999
    frame_mod, _ = build_feature_frame(sub_mod, horizon_months=6)
    early = (frame["is_future"] == 0) & (frame["m_num"] < 30 + MIN_LAG) & (frame["m_num"] != 30)
    assert (frame.loc[early, "lag_6"].fillna(-1) == frame_mod.loc[early, "lag_6"].fillna(-1)).all()
    assert (frame.loc[early, "rmean_6"].fillna(-1) == frame_mod.loc[early, "rmean_6"].fillna(-1)).all()

    # Deliberately injecting a leaky lag_6 fails verify_no_leakage
    bad = frame.copy()
    bad["lag_6"] = bad["units"] + 50.0
    with pytest.raises(AssertionError):
        verify_no_leakage(bad)


def test_chronological_splits_ordered(ev_home):
    panel, _ = run_cleaning(load_ev_sales(ev_home.raw))
    sub = select_series(panel, n_series=6)
    frame, _ = build_feature_frame(sub, horizon_months=6)
    sp = chronological_split(int(sub["m_num"].max()), val_months=6, test_months=6)
    tr = make_supervised(frame, sp["train"])
    va = make_supervised(frame, sp["val"])
    te = make_supervised(frame, sp["test"])
    assert tr["m_num"].max() < va["m_num"].min()
    assert va["m_num"].max() < te["m_num"].min()
