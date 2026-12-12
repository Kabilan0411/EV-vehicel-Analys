"""DemandSense AI (India EV) REST API.

Run: uvicorn api.main:app --reload
"""
from __future__ import annotations

import json
from datetime import date, datetime
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src import demand_risk
from src.config import get_paths
from src.data_loader import validate_dataset

app = FastAPI(
    title="DemandSense AI — India EV API",
    version="2.0.0",
    description="India EV demand analytics, statistical profiling, 12-month ML forecasting, and risk indicators.",
)

HINT = "Artifact not found. Place EV_Dataset.csv in data/raw/ and run `python run_pipeline.py`."


@lru_cache(maxsize=32)
def _read(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def _load(name: str) -> pd.DataFrame:
    p = get_paths().processed / name
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"{name}: {HINT}")
    return _read(str(p), p.stat().st_mtime)


def _records(df: pd.DataFrame) -> list[dict]:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    out = out.replace([np.inf, -np.inf], np.nan).astype(object)
    out = out.where(pd.notna(out), None)
    return out.to_dict("records")


@app.get("/health", tags=["system"])
def health() -> dict:
    p = get_paths().processed
    ready = all((p / n).is_file() for n in ("monthly_totals.parquet", "forecasts.parquet"))
    return {"status": "ok", "time": datetime.now().isoformat(timespec="seconds"), "artifacts_ready": ready}


@app.get("/dataset/info", tags=["dataset"])
def dataset_info() -> dict:
    paths = get_paths()
    validation = validate_dataset(paths.raw)
    info_path = paths.processed / "dataset_info.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else None
    if info is None and not validation["valid"]:
        raise HTTPException(status_code=404, detail="EV dataset missing or invalid. " + HINT)
    return {"validation": validation, "info": info}


@app.get("/sales/summary", tags=["sales"])
def sales_summary(
    start: date | None = Query(None, description="First month (YYYY-MM-DD)"),
    end: date | None = Query(None, description="Last month (YYYY-MM-DD)"),
    state: str | None = Query(None, examples=["Maharashtra"]),
    vehicle_category: str | None = Query(None, examples=["2-Wheelers"]),
    freq: Literal["M", "Q", "Y"] = "M",
) -> dict:
    df = _load("agg_state_month.parquet").assign(date=lambda d: pd.to_datetime(d["date"]))
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    if state:
        df = df[df["state"].astype(str) == state]
    if vehicle_category:
        df = df[df["vehicle_category"].astype(str) == vehicle_category]
    if df.empty:
        raise HTTPException(status_code=404, detail="No EV sales data for the given filters")
    monthly = df.groupby("date")[["units"]].sum()
    alias = {"M": "MS", "Q": "QS", "Y": "YS"}[freq]
    series = monthly.resample(alias).sum().reset_index()
    return {
        "filters": {"start": start, "end": end, "state": state, "vehicle_category": vehicle_category, "freq": freq},
        "total_units": int(monthly["units"].sum()),
        "avg_monthly_units": round(float(monthly["units"].mean()), 2),
        "first_date": str(monthly.index.min().date()),
        "last_date": str(monthly.index.max().date()),
        "series": _records(series),
    }


@app.get("/forecast", tags=["forecast"])
def forecast(
    horizon: int = Query(6, ge=1, le=6, description="Months ahead (1-6)"),
    state: str | None = Query(None, examples=["Maharashtra"]),
    vehicle_category: str | None = Query(None, examples=["2-Wheelers"]),
    vehicle_class: str | None = None,
    aggregate: bool = Query(False, description="Sum matching series per month"),
) -> dict:
    fc = _load("forecasts.parquet")
    fc = fc[fc["horizon_month"] <= horizon]
    for col, val in (("state", state), ("vehicle_category", vehicle_category), ("vehicle_class", vehicle_class)):
        if val:
            fc = fc[fc[col].astype(str) == val]
    if fc.empty:
        raise HTTPException(status_code=404, detail="No forecast found for this selection.")
    n_series = int(fc["series_id"].nunique())
    body = fc.groupby("date", as_index=False)["forecast"].sum() if aggregate else fc[
        ["state", "vehicle_category", "vehicle_class", "date", "horizon_month", "forecast"]
    ]
    return {
        "note": "Values are 12-month ML forecasts, not observed registrations.",
        "model": str(fc["model"].iloc[0]),
        "horizon_months": horizon,
        "n_series": n_series,
        "total_forecast_units": round(float(fc["forecast"].sum()), 2),
        "forecasts": _records(body.round({"forecast": 2})),
    }


@app.get("/demand/risk", tags=["risk"])
def get_demand_risk(
    risk_flag: str | None = Query(None, description="Substring e.g. 'surge', 'slowdown', 'Volatile'"),
    abc_class: Literal["A", "B", "C"] | None = None,
    state: str | None = None,
    limit: int = Query(50, ge=1, le=1000),
) -> dict:
    r = _load("demand_risk.parquet")
    if risk_flag:
        r = r[r["risk_flag"].str.contains(risk_flag, case=False, regex=False)]
    if abc_class:
        r = r[r["abc_class"] == abc_class]
    if state:
        r = r[r["state"] == state]
    cols = [
        "state", "vehicle_category", "vehicle_class", "abc_class",
        "recent_mean_6m", "forecast_mean_12m", "forecast_change_pct", "cv_12m",
        "trend_label", "risk_flag", "risk_score",
    ]
    return {"disclaimer": demand_risk.DISCLAIMER, "n_matching": int(len(r)), "items": _records(r[cols].head(limit).round(3))}


class AllocationRow(BaseModel):
    state: str
    vehicle_class: str
    allocated_units: float = Field(ge=0)
    lead_time_months: float = Field(gt=0)
    safety_stock: float | None = Field(default=None, ge=0)


@app.post("/demand/allocation", tags=["risk"])
def allocation(rows: list[AllocationRow], review_months: int = Query(3, ge=0, le=24)) -> dict:
    if not rows:
        raise HTTPException(status_code=422, detail="Provide at least one allocation row")
    risk = _load("demand_risk.parquet")
    cap = pd.DataFrame([r.model_dump() for r in rows])
    try:
        plan = demand_risk.allocation_plan(risk, cap, review_months=review_months)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"n_rows": int(len(plan)), "plan": _records(plan.round(2))}
