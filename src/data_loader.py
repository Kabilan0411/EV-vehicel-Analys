"""Loading and schema validation for the India EV Sales dataset."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from src.config import EV_REQUIRED_COLS, REQUIRED_FILES, STATE_TO_REGION, get_logger

log = get_logger(__name__)

UPLOAD_HELP = (
    "Place `EV_Dataset.csv` inside `data/raw/` (or upload it on the dashboard's **Data Setup** page). "
    "Required columns: " + ", ".join(EV_REQUIRED_COLS)
)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when `EV_Dataset.csv` is missing."""


class SchemaError(ValueError):
    """Raised when the CSV does not match the expected EV dataset schema."""


def validate_schema(columns) -> list[str]:
    """Return a list of schema problems (empty list = valid)."""
    cols = [str(c).strip() for c in columns]
    return [f"missing column '{c}'" for c in EV_REQUIRED_COLS if c not in cols]


def validate_dataset(raw_dir: Path) -> dict:
    """Check that `EV_Dataset.csv` exists and has the expected header."""
    raw_dir = Path(raw_dir)
    fname = REQUIRED_FILES["ev_sales"]
    path = raw_dir / fname
    entry = {"filename": fname, "exists": path.is_file(), "problems": []}
    if path.is_file():
        entry["size_mb"] = round(path.stat().st_size / 1e6, 2)
        try:
            header = pd.read_csv(path, nrows=0).columns
            entry["problems"] = validate_schema(header)
        except Exception as exc:
            entry["problems"] = [f"cannot read file: {exc}"]
    else:
        entry["problems"] = ["file not found"]
    return {
        "raw_dir": str(raw_dir),
        "files": {"ev_sales": entry},
        "valid": len(entry["problems"]) == 0,
    }


def require_dataset(raw_dir: Path) -> None:
    """Raise DatasetNotFoundError unless the EV dataset is present and valid."""
    rep = validate_dataset(raw_dir)
    if not rep["valid"]:
        probs = "; ".join(rep["files"]["ev_sales"]["problems"])
        raise DatasetNotFoundError(f"EV dataset is not ready ({probs}).\n{UPLOAD_HELP}")


def save_uploaded_csv(file_obj: BinaryIO, raw_dir: Path) -> Path:
    """Validate an uploaded EV CSV header and atomically store it in ``raw_dir``."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    fname = REQUIRED_FILES["ev_sales"]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv", dir=raw_dir) as tmp:
        shutil.copyfileobj(file_obj, tmp, length=1024 * 1024)
        tmp_path = Path(tmp.name)
    try:
        header = pd.read_csv(tmp_path, nrows=0).columns
        problems = validate_schema(header)
        if problems:
            raise SchemaError(f"{fname} failed validation: " + "; ".join(problems))
        dest = raw_dir / fname
        tmp_path.replace(dest)
        log.info("Saved %s", dest)
        return dest
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_ev_sales(raw_dir: Path) -> pd.DataFrame:
    """Load `EV_Dataset.csv` and normalize column names, dates, and region labels."""
    path = Path(raw_dir) / REQUIRED_FILES["ev_sales"]
    if not path.is_file():
        raise DatasetNotFoundError(f"Missing {path}.\n{UPLOAD_HELP}")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    problems = validate_schema(df.columns)
    if problems:
        raise SchemaError("EV_Dataset.csv: " + "; ".join(problems))

    for col in ("State", "Vehicle_Class", "Vehicle_Category", "Vehicle_Type", "Month_Name"):
        df[col] = df[col].astype(str).str.strip()

    parsed = pd.to_datetime(df["Date"], errors="coerce")
    if parsed.isna().any():
        bad = int(parsed.isna().sum())
        raise SchemaError(f"EV_Dataset.csv has {bad} unparseable Date rows")

    out = pd.DataFrame({
        "date": parsed.dt.to_period("M").dt.to_timestamp(),
        "year": parsed.dt.year.astype("int16"),
        "month": parsed.dt.month.astype("int8"),
        "month_name": df["Month_Name"].str.lower(),
        "state": df["State"],
        "region": df["State"].map(STATE_TO_REGION).fillna("Other"),
        "vehicle_class": df["Vehicle_Class"],
        "vehicle_category": df["Vehicle_Category"],
        "vehicle_type": df["Vehicle_Type"],
        "units": pd.to_numeric(df["EV_Sales_Quantity"], errors="coerce"),
    })
    out["series_id"] = out["state"] + "__" + out["vehicle_class"]
    return out


def dataset_info(panel: pd.DataFrame, raw_df: pd.DataFrame | None = None) -> dict:
    """Compact metadata summary of the loaded EV dataset."""
    src = raw_df if raw_df is not None else panel
    by_series = panel.groupby("series_id", observed=True)["units"].sum()
    return {
        "dataset": "India EV Sales Dataset",
        "n_raw_rows": int(len(src)),
        "n_panel_rows": int(len(panel)),
        "n_nonzero_rows": int((src["units"] > 0).sum()),
        "n_series_total": int(panel["series_id"].nunique()),
        "n_series_active": int((by_series > 0).sum()),
        "n_states": int(panel["state"].nunique()),
        "n_regions": int(panel["region"].nunique()),
        "n_categories": int(panel["vehicle_category"].nunique()),
        "n_types": int(panel["vehicle_type"].nunique()),
        "n_classes": int(panel["vehicle_class"].nunique()),
        "n_months": int(panel["date"].nunique()),
        "first_date": str(pd.to_datetime(panel["date"]).min().date()),
        "last_date": str(pd.to_datetime(panel["date"]).max().date()),
        "total_units": int(panel["units"].sum()),
        "states": sorted(panel["state"].astype(str).unique()),
        "regions": sorted(panel["region"].astype(str).unique()),
        "categories": sorted(panel["vehicle_category"].astype(str).unique()),
        "types": sorted(panel["vehicle_type"].astype(str).unique()),
    }
