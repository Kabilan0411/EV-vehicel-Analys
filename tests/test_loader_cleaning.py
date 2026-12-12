"""Tests for EV data loader, schema validation and panel cleaning."""
from __future__ import annotations

import io
import pandas as pd
import pytest

from src.data_cleaning import run_cleaning, series_outlier_summary
from src.data_loader import DatasetNotFoundError, SchemaError, load_ev_sales, save_uploaded_csv, validate_dataset


def test_validate_and_missing(tmp_path):
    rep = validate_dataset(tmp_path)
    assert not rep["valid"]
    with pytest.raises(DatasetNotFoundError):
        load_ev_sales(tmp_path)


def test_upload_rejects_bad_schema(tmp_path):
    bad_csv = io.BytesIO(b"col_a,col_b\n1,2\n")
    with pytest.raises(SchemaError):
        save_uploaded_csv(bad_csv, tmp_path)


def test_cleaning_balances_panel_and_clips_negatives(ev_home):
    raw = load_ev_sales(ev_home.raw)
    # Drop one row and inject one negative value to verify balancing + clipping
    raw_mod = raw.iloc[1:].copy()
    raw_mod.iloc[0, raw_mod.columns.get_loc("units")] = -5.0
    panel, report = run_cleaning(raw_mod)
    assert report["negative_units_clipped"] == 1
    assert report["sparse_months_filled_with_zero"] == 1
    assert (panel["units"] >= 0).all()
    assert len(panel) == 6 * 48
    out = series_outlier_summary(panel)
    assert not out.empty
