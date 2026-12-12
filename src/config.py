"""Central configuration, paths, EV regional hierarchy and logging for DemandSense AI."""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- EV Dataset definition -------------------------------------------------
REQUIRED_FILES = {"ev_sales": "EV_Dataset.csv"}
EV_REQUIRED_COLS = [
    "Year", "Month_Name", "Date", "State",
    "Vehicle_Class", "Vehicle_Category", "Vehicle_Type", "EV_Sales_Quantity",
]
SERIES_ID_COLS = ["series_id", "state", "region", "vehicle_class", "vehicle_category", "vehicle_type"]

STATE_TO_REGION: dict[str, str] = {
    # North
    "Delhi": "North", "Haryana": "North", "Himachal Pradesh": "North",
    "Jammu and Kashmir": "North", "Ladakh": "North", "Punjab": "North",
    "Rajasthan": "North", "Uttarakhand": "North", "Uttar Pradesh": "North",
    "Chandigarh": "North",
    # South
    "Andhra Pradesh": "South", "Karnataka": "South", "Kerala": "South",
    "Puducherry": "South", "Tamil Nadu": "South", "Telangana": "South",
    "Andaman & Nicobar Island": "South", "Lakshadweep": "South",
    # West
    "Goa": "West", "Gujarat": "West", "Maharashtra": "West", "DNH and DD": "West",
    # East
    "Bihar": "East", "Jharkhand": "East", "Odisha": "East", "West Bengal": "East",
    # Central
    "Chhattisgarh": "Central", "Madhya Pradesh": "Central",
    # Northeast
    "Arunachal Pradesh": "Northeast", "Assam": "Northeast", "Manipur": "Northeast",
    "Meghalaya": "Northeast", "Mizoram": "Northeast", "Nagaland": "Northeast",
    "Sikkim": "Northeast", "Tripura": "Northeast",
}

# --- Monthly Modelling defaults -------------------------------------------
FORECAST_MONTHS = 6           # 6-month direct forecast horizon
HORIZONS = (1, 3, 6)
VAL_MONTHS = 6
TEST_MONTHS = 6
RANDOM_STATE = 42
DEFAULT_N_SERIES = 500        # covers all active (State, Vehicle_Class) series


@dataclass(frozen=True)
class Paths:
    """Resolved project locations."""

    home: Path

    @property
    def data(self) -> Path:
        return self.home / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def sample(self) -> Path:
        return self.data / "sample"

    @property
    def models(self) -> Path:
        return self.home / "models"

    @property
    def reports(self) -> Path:
        return self.home / "reports"

    @property
    def powerbi(self) -> Path:
        return self.home / "powerbi"

    @property
    def database(self) -> Path:
        return self.home / "database"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.sample, self.models, self.reports, self.powerbi, self.database):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(home: str | os.PathLike | None = None) -> Paths:
    """Return project paths. Priority: argument > DEMANDSENSE_HOME > project root."""
    base = home or os.getenv("DEMANDSENSE_HOME") or PROJECT_ROOT
    return Paths(Path(base).expanduser().resolve())


def setup_logging(level: str | int | None = None) -> None:
    """Configure console logging once (safe to call repeatedly)."""
    root = logging.getLogger()
    if root.handlers:
        return
    level = level or os.getenv("LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


def get_database_url(paths: Paths | None = None) -> str:
    """Database URL from environment, defaulting to local SQLite in ``database/ev_demandsense.db``."""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except Exception:
        pass
    url = os.getenv("DATABASE_URL")
    if url:
        return url
    db_file = (paths.database if paths else get_paths().database) / "ev_demandsense.db"
    return f"sqlite:///{db_file.as_posix()}"
