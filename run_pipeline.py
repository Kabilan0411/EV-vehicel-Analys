"""Command-line entry point: python run_pipeline.py --n-series 500"""
from __future__ import annotations

import argparse
import sys

from src.config import DEFAULT_N_SERIES, get_logger
from src.data_loader import DatasetNotFoundError
from src.pipeline import run_all

log = get_logger("run_pipeline")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run the DemandSense AI India EV pipeline on data/raw/EV_Dataset.csv")
    p.add_argument("--home", default=None, help="Project home (default: this folder / $DEMANDSENSE_HOME)")
    p.add_argument("--n-series", type=int, default=DEFAULT_N_SERIES,
                   help="Max active (State, Vehicle_Class) series to model (default %(default)s)")
    p.add_argument("--states", nargs="*", default=None, help="Optional list of state names to model")
    p.add_argument("--skip-ml", action="store_true", help="Only data cleaning, EDA & statistical tests")
    p.add_argument("--fast", action="store_true", help="Smaller models (quick smoke run)")
    p.add_argument("--no-db", action="store_true", help="Skip loading artifacts into SQLite/PostgreSQL")
    p.add_argument("--no-exports", action="store_true", help="Skip Excel & Power BI exports")
    a = p.parse_args(argv)
    try:
        run_all(
            home=a.home,
            n_series=a.n_series,
            states=a.states,
            skip_ml=a.skip_ml,
            fast=a.fast,
            with_db=not a.no_db,
            with_exports=not a.no_exports,
        )
    except DatasetNotFoundError as exc:
        log.error("%s", exc)
        return 2
    except Exception:
        log.exception("Pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
