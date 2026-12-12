"""Leakage-safe monthly feature engineering for 6-month EV demand forecasting.

Design (direct, lag >= FORECAST_MONTHS = 6)
-------------------------------------------
To predict EV units in target month ``M`` from any forecast origin ``O = M - h``
with ``1 <= h <= 6``:
* All historical sales features (lags 6, 7, 12, 18, 24 and rolling stats over
  3, 6, 12 months ending 6 months before ``M``) depend solely on months ``<= M - 6``.
* Calendar features (month, quarter, cyclical sin/cos, India fiscal year-end
  and festive Q4 indicators) and entity codes are known in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_N_SERIES, FORECAST_MONTHS, TEST_MONTHS, VAL_MONTHS, get_logger

log = get_logger(__name__)

MIN_LAG = FORECAST_MONTHS  # 6 months
LAGS = (6, 7, 12, 18, 24)
ROLL_WINDOWS = (3, 6, 12)
CAT_COLS = ["series_id", "state", "region", "vehicle_category", "vehicle_type", "vehicle_class"]
CAT_CODE_COLS = [f"{c}_code" for c in CAT_COLS]
CALENDAR_FEATURES = [
    "month", "year", "quarter", "month_sin", "month_cos",
    "is_fy_end", "is_festive_q4", "m_num", "series_age_months",
]
LAG_FEATURES = [f"lag_{k}" for k in LAGS] + ["lag_mean_yoy", "lag_yoy_ratio"]
ROLL_FEATURES = [f"rmean_{w}" for w in ROLL_WINDOWS] + [f"rstd_{w}" for w in ROLL_WINDOWS] + ["trend_ratio"]
FEATURE_COLS = CAT_CODE_COLS + CALENDAR_FEATURES + LAG_FEATURES + ROLL_FEATURES
TARGET = "units"


def feature_dictionary() -> pd.DataFrame:
    """Documentation table: feature name, group and plain-language meaning."""
    rows = [
        *[(c, "identifier", f"Integer code of {c.replace('_code', '')}") for c in CAT_CODE_COLS],
        ("month", "calendar", "Calendar month (1-12)"),
        ("year", "calendar", "Calendar year"),
        ("quarter", "calendar", "Calendar quarter (1-4)"),
        ("month_sin", "calendar", "Cyclical sine encoding of month"),
        ("month_cos", "calendar", "Cyclical cosine encoding of month"),
        ("is_fy_end", "calendar", "1 in March (Indian fiscal year-end registration spike)"),
        ("is_festive_q4", "calendar", "1 in Oct-Dec (festive quarter)"),
        ("m_num", "calendar", "Sequential month index (captures secular EV adoption trend)"),
        ("series_age_months", "lifecycle", "Months since the first non-zero EV sale in this series"),
        *[(f"lag_{k}", "lag", f"EV units sold {k} months before target month") for k in LAGS],
        ("lag_mean_yoy", "lag", "Average of lag_12 and lag_24 (multi-year seasonal anchor)"),
        ("lag_yoy_ratio", "lag", "Ratio (lag_12 + 1) / (lag_24 + 1) capturing prior annual pace"),
        *[(f"rmean_{w}", "rolling", f"Mean monthly EV units over {w}m ending {MIN_LAG}m before target") for w in ROLL_WINDOWS],
        *[(f"rstd_{w}", "rolling", f"Std of monthly EV units over {w}m ending {MIN_LAG}m before target") for w in ROLL_WINDOWS],
        ("trend_ratio", "rolling", f"rmean_3 / rmean_12 (acceleration before the {MIN_LAG}m lag cutoff)"),
    ]
    return pd.DataFrame(rows, columns=["feature", "group", "description"])


def select_series(panel: pd.DataFrame, n_series: int = DEFAULT_N_SERIES,
                  states: list[str] | None = None) -> pd.DataFrame:
    """Select up to ``n_series`` active (State, Vehicle_Class) series ranked by total EV units."""
    if n_series < 1:
        raise ValueError("n_series must be >= 1")
    sub = panel
    if states:
        sub = sub[sub["state"].astype(str).isin(states)]
        if sub.empty:
            raise ValueError(f"No EV series found for states {states}")
    totals = sub.groupby("series_id", observed=True)["units"].sum()
    active = totals[totals > 0].sort_values(ascending=False)
    chosen = active.index[:n_series]
    if len(chosen) == 0:
        raise ValueError("No active (>0 sales) series available for modelling")
    return sub[sub["series_id"].isin(chosen)].sort_values(["series_id", "m_num"]).reset_index(drop=True).copy()


def _add_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    dt = pd.to_datetime(df["date"])
    m = dt.dt.month.astype(int)
    df["month"] = m.astype("int8")
    df["year"] = dt.dt.year.astype("int16")
    df["quarter"] = dt.dt.quarter.astype("int8")
    df["month_sin"] = np.sin(2 * np.pi * m / 12.0).astype("float32")
    df["month_cos"] = np.cos(2 * np.pi * m / 12.0).astype("float32")
    df["is_fy_end"] = (m == 3).astype("int8")
    df["is_festive_q4"] = m.isin([10, 11, 12]).astype("int8")
    return df


def build_feature_frame(panel_sub: pd.DataFrame, horizon_months: int = FORECAST_MONTHS) -> tuple[pd.DataFrame, dict]:
    """Build the leakage-safe feature table for observed + ``horizon_months`` future months."""
    obs = panel_sub.sort_values(["series_id", "m_num"]).reset_index(drop=True).copy()
    last_date = pd.to_datetime(obs["date"]).max()
    last_m = int(obs["m_num"].max())

    meta_cols = ["series_id", "state", "region", "vehicle_category", "vehicle_type", "vehicle_class"]
    meta = obs[meta_cols].drop_duplicates("series_id").sort_values("series_id").reset_index(drop=True)
    n_series = len(meta)
    n_obs = obs["m_num"].nunique()
    if len(obs) != n_series * n_obs:
        raise ValueError("Panel must be balanced (every series must have the same number of months)")

    # Build future rows
    fut_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=horizon_months, freq="MS")
    fut_grid = meta.assign(_k=1).merge(
        pd.DataFrame({"date": fut_dates, "m_num": np.arange(last_m + 1, last_m + 1 + horizon_months, dtype="int16"), "_k": 1}),
        on="_k",
    ).drop(columns="_k")
    fut_grid["units"] = np.nan
    fut_grid["is_future"] = np.int8(1)

    obs["is_future"] = np.int8(0)
    cols = meta_cols + ["date", "m_num", "units", "is_future"]
    frame = pd.concat([obs[cols], fut_grid[cols]], ignore_index=True)
    frame = frame.sort_values(["series_id", "m_num"]).reset_index(drop=True)
    frame = _add_calendar_columns(frame)

    # Categorical encodings
    encoders: dict[str, list[str]] = {}
    for c in CAT_COLS:
        cats = sorted(frame[c].astype(str).unique())
        encoders[c] = cats
        frame[f"{c}_code"] = pd.Categorical(frame[c].astype(str), categories=cats).codes.astype("int32")

    # Reshaped matrix (n_series, n_total_months) for leak-free vectorised lags/rolling
    n_total = n_obs + horizon_months
    mat = frame["units"].to_numpy(dtype=np.float32).reshape(n_series, n_total)

    # Lifecycle age (months since first non-zero observed sale)
    obs_mat = mat[:, :n_obs]
    has_sale = (obs_mat > 0)
    first_idx = np.where(has_sale.any(axis=1), has_sale.argmax(axis=1), n_total)
    m_grid = np.arange(n_total)[None, :]
    frame["series_age_months"] = np.maximum(0, m_grid - first_idx[:, None]).ravel().astype("int16")

    # Lags (>= MIN_LAG = 12)
    for k in LAGS:
        shifted = np.full_like(mat, np.nan)
        shifted[:, k:] = mat[:, :-k]
        frame[f"lag_{k}"] = shifted.ravel()
    frame["lag_mean_yoy"] = ((frame["lag_12"] + frame["lag_24"]) / 2.0).astype("float32")
    frame["lag_yoy_ratio"] = ((frame["lag_12"] + 1.0) / (frame["lag_24"] + 1.0)).astype("float32")

    # Rolling stats ending at t - MIN_LAG (i.e. shift by MIN_LAG, then roll over window w)
    base_shift = np.full_like(mat, np.nan)
    base_shift[:, MIN_LAG:] = mat[:, :-MIN_LAG]
    base_df = pd.DataFrame(base_shift.T)
    for w in ROLL_WINDOWS:
        rm = base_df.rolling(w, min_periods=w).mean().to_numpy().T.ravel()
        rs = base_df.rolling(w, min_periods=w).std(ddof=1).to_numpy().T.ravel()
        frame[f"rmean_{w}"] = rm.astype("float32")
        frame[f"rstd_{w}"] = rs.astype("float32")
    frame["trend_ratio"] = np.where(
        frame["rmean_12"] > 0, frame["rmean_3"] / frame["rmean_12"], 1.0
    ).astype("float32")

    return frame, encoders


def chronological_split(last_m: int, val_months: int = VAL_MONTHS, test_months: int = TEST_MONTHS) -> dict[str, tuple[int, int]]:
    """Return inclusive (start_m, end_m) ranges for train < validation < test."""
    test_start = last_m - test_months + 1
    val_end = test_start - 1
    val_start = val_end - val_months + 1
    train_end = val_start - 1
    if train_end < 24:
        raise ValueError(f"Not enough historical months ({last_m}) for split + 24m lag warm-up")
    return {"train": (1, train_end), "val": (val_start, val_end), "test": (test_start, last_m)}


def make_supervised(frame: pd.DataFrame, m_range: tuple[int, int]) -> pd.DataFrame:
    """Slice observed rows within ``m_range`` having complete lag/rolling features."""
    lo, hi = m_range
    sub = frame[(frame["is_future"] == 0) & (frame["m_num"] >= lo) & (frame["m_num"] <= hi)]
    sub = sub[sub[FEATURE_COLS].notna().all(axis=1) & sub[TARGET].notna()]
    return sub.reset_index(drop=True)


def verify_no_leakage(frame: pd.DataFrame, n_checks: int = 12, seed: int = 42) -> dict[str, bool]:
    """Verify minimum lag >= MIN_LAG and exact agreement with shifted historical sales."""
    if min(LAGS) < MIN_LAG:
        raise AssertionError(f"Lag {min(LAGS)} < MIN_LAG {MIN_LAG}")
    obs = frame[frame["is_future"] == 0]
    eligible = obs[obs["lag_24"].notna() & obs["rmean_6"].notna()]
    if eligible.empty:
        raise AssertionError("No rows with complete features to verify")

    rng = np.random.default_rng(seed)
    sample = eligible.iloc[rng.choice(len(eligible), size=min(n_checks, len(eligible)), replace=False)]
    for _, row in sample.iterrows():
        sid, m = row["series_id"], int(row["m_num"])
        hist = obs[(obs["series_id"] == sid) & (obs["m_num"] <= m - MIN_LAG)].sort_values("m_num")
        expected_lag = float(hist.loc[hist["m_num"] == m - MIN_LAG, "units"].iloc[0])
        if not np.isclose(float(row[f"lag_{MIN_LAG}"]), expected_lag):
            raise AssertionError(f"Leakage/mismatch on lag_{MIN_LAG} for {sid} at m={m}")
        expected_rm6 = float(hist.tail(6)["units"].mean())
        if not np.isclose(float(row["rmean_6"]), expected_rm6, rtol=1e-4, atol=1e-4):
            raise AssertionError(f"Leakage/mismatch on rmean_6 for {sid} at m={m}")
    return {"min_lag_ok": True, "lags_match": True, "rolling_match": True}
