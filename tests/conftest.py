"""Shared pytest fixtures generating an in-memory EV dataset in EV_Dataset.csv layout."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import Paths


@pytest.fixture()
def ev_home(tmp_path) -> Paths:
    """Create a temporary project home with a synthetic 48-month EV_Dataset.csv."""
    paths = Paths(tmp_path).ensure()
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=48, freq="MS")
    specs = [
        ("Maharashtra", "M-CYCLE/SCOOTER", "2-Wheelers", "2W_Personal", 120.0),
        ("Karnataka", "M-CYCLE/SCOOTER", "2-Wheelers", "2W_Personal", 90.0),
        ("Tamil Nadu", "MOTOR CAR", "4-Wheelers", "4W_Personal", 40.0),
        ("Delhi", "THREE WHEELER (PASSENGER)", "3-Wheelers", "3W_Shared", 75.0),
        ("Gujarat", "BUS", "Bus", "Bus", 12.0),
        ("Kerala", "MOPED", "2-Wheelers", "2W_Personal", 30.0),
    ]
    rows = []
    for t_idx, dt in enumerate(dates):
        seasonal = 1.0 + 0.2 * np.sin(2 * np.pi * dt.month / 12.0)
        trend = 1.0 + 0.02 * t_idx
        for st, vc, vcat, vtype, base in specs:
            qty = max(0, int(round(base * seasonal * trend + rng.normal(0, base * 0.1))))
            rows.append({
                "Year": float(dt.year),
                "Month_Name": dt.strftime("%b").lower(),
                "Date": f"{dt.month}/{dt.day}/{dt.year}",
                "State": st,
                "Vehicle_Class": vc,
                "Vehicle_Category": vcat,
                "Vehicle_Type": vtype,
                "EV_Sales_Quantity": float(qty),
            })
    pd.DataFrame(rows).to_csv(paths.raw / "EV_Dataset.csv", index=False)
    return paths
