"""Monthly baselines, classical time-series tools and 12-month future forecasts."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import HORIZONS


def naive_forecast(history: np.ndarray, horizon: int, season: int = 12) -> np.ndarray:
    """Seasonal naive: repeat the last ``season`` observed months (default: prior 12 months)."""
    h = np.asarray(history, dtype=float)
    if h.ndim != 2 or h.shape[1] < season:
        raise ValueError(f"history needs shape (n_series, >= {season})")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    last = h[:, -season:]
    reps = int(np.ceil(horizon / season))
    return np.tile(last, (1, reps))[:, :horizon]


def moving_average_forecast(history: np.ndarray, horizon: int, window: int = 6) -> np.ndarray:
    """Flat forecast equal to the mean of the last ``window`` months."""
    h = np.asarray(history, dtype=float)
    if h.ndim != 2 or h.shape[1] < 1:
        raise ValueError("history must be a non-empty 2-D array")
    if horizon < 1 or window < 1:
        raise ValueError("horizon and window must be >= 1")
    m = np.nanmean(h[:, -window:], axis=1, keepdims=True)
    return np.repeat(m, horizon, axis=1)


def baseline_predictions(sales_mat: np.ndarray, m_nums: np.ndarray, start_m: int, n_months: int,
                         kind: str, window: int = 6) -> np.ndarray:
    """Forecast months ``start_m .. start_m+n_months-1`` using only months < ``start_m``."""
    end = int(np.searchsorted(m_nums, start_m))
    hist = sales_mat[:, :end]
    if kind == "naive":
        return naive_forecast(hist, n_months, season=12)
    if kind == "moving_average":
        return moving_average_forecast(hist, n_months, window=window)
    raise ValueError("kind must be 'naive' or 'moving_average'")


def adf_test(series, regression: str = "c", alpha: float = 0.05) -> dict:
    """Augmented Dickey-Fuller stationarity test."""
    from statsmodels.tsa.stattools import adfuller

    y = pd.Series(series).dropna().astype(float)
    if len(y) < 15:
        raise ValueError("ADF test needs at least 15 observations")
    if y.nunique() < 2:
        raise ValueError("ADF test needs a non-constant series")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        res = adfuller(y, regression=regression, autolag="AIC")
    stat, p, lags, nobs, crit = res[0], res[1], res[2], res[3], res[4]
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "used_lags": int(lags),
        "n_obs": int(nobs),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "stationary": bool(p < alpha),
        "alpha": alpha,
    }


def decompose_series(series: pd.Series, period: int = 12, model: str = "additive") -> pd.DataFrame:
    """Classical seasonal decomposition (default period=12 months)."""
    from statsmodels.tsa.seasonal import seasonal_decompose

    y = pd.Series(series).astype(float)
    if len(y) < 2 * period:
        raise ValueError(f"Series must cover at least {2 * period} months")
    try:
        res = seasonal_decompose(y, model=model, period=period, extrapolate_trend="period")
    except ValueError:
        res = seasonal_decompose(y, model=model, period=period, extrapolate_trend="freq")
    return pd.DataFrame({
        "observed": res.observed,
        "trend": res.trend,
        "seasonal": res.seasonal,
        "resid": res.resid,
    })


def exponential_smoothing_forecast(series, horizon: int, seasonal_periods: int = 12) -> np.ndarray:
    """Holt-Winters damped-trend exponential smoothing for monthly EV demand."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.asarray(series, dtype=float)
    if len(y) < 2 * seasonal_periods + 1:
        raise ValueError("Need at least two full annual cycles")
    model = ExponentialSmoothing(
        y, trend="add", damped_trend=True, seasonal="add",
        seasonal_periods=seasonal_periods, initialization_method="estimated",
    ).fit()
    return np.clip(model.forecast(horizon), 0, None)


def forecast_future(bundle: dict, frame: pd.DataFrame, last_observed_m: int) -> pd.DataFrame:
    """Forecast future rows (``is_future == 1``) with a saved model bundle."""
    fut = frame[frame["is_future"] == 1]
    if fut.empty:
        raise ValueError("Frame contains no future rows")
    cols = bundle["feature_cols"]
    ok = fut[cols].notna().all(axis=1)
    skipped = int((~ok).sum())
    fut = fut[ok]
    pred = np.clip(np.asarray(bundle["model"].predict(fut[cols])), 0, None)
    out = fut[
        ["series_id", "state", "region", "vehicle_category", "vehicle_type", "vehicle_class", "date", "m_num"]
    ].copy()
    out["horizon_month"] = (out["m_num"] - last_observed_m).astype(int)
    out["forecast"] = pred.astype(np.float32)
    out["model"] = bundle["model_name"]
    out.attrs["skipped_rows"] = skipped
    return out.drop(columns="m_num").reset_index(drop=True)


def summarize_horizons(forecast: pd.DataFrame, by: list[str] | None = None,
                       horizons: tuple[int, ...] = HORIZONS) -> pd.DataFrame:
    """Total forecast units over the next 3 / 6 / 12 months."""
    rows = []
    for h in horizons:
        sub = forecast[forecast["horizon_month"] <= h]
        g = (
            sub.groupby(by, observed=True)["forecast"].sum().reset_index()
            if by
            else pd.DataFrame({"forecast": [sub["forecast"].sum()]})
        )
        g["horizon_months"] = h
        rows.append(g)
    return pd.concat(rows, ignore_index=True)
