"""SQL access layer (SQLite by default, PostgreSQL via DATABASE_URL).

Usage:
    python -m database.db_connection --init
    python -m database.db_connection --load
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import Paths, get_database_url, get_logger, get_paths

log = get_logger(__name__)
PG_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SQLITE_SCHEMA_PATH = Path(__file__).with_name("schema_sqlite.sql")


def get_engine(url: str | None = None, paths: Paths | None = None) -> Engine:
    resolved = url or get_database_url(paths)
    if resolved.startswith("sqlite:///"):
        db_path = Path(resolved.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(resolved, pool_pre_ping=True, future=True)


def init_schema(engine: Engine | None = None, paths: Paths | None = None) -> None:
    engine = engine or get_engine(paths=paths)
    is_sqlite = engine.dialect.name == "sqlite"
    sql_path = SQLITE_SCHEMA_PATH if is_sqlite else PG_SCHEMA_PATH
    sql = sql_path.read_text(encoding="utf-8")
    raw = engine.raw_connection()
    try:
        if is_sqlite:
            raw.executescript(sql)
        else:
            with raw.cursor() as cur:
                cur.execute(sql)
        raw.commit()
    finally:
        raw.close()
    log.info("Database schema initialised (%s)", engine.dialect.name)


def run_query(sql: str, engine: Engine | None = None, params: dict | None = None,
              paths: Paths | None = None) -> pd.DataFrame:
    engine = engine or get_engine(paths=paths)
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def _insert_ignore(engine: Engine, df: pd.DataFrame, table: str, columns: list[str], conflict: str) -> int:
    if df.empty:
        return 0
    stg = f"_stg_{table}"
    df[columns].to_sql(stg, engine, if_exists="replace", index=False, chunksize=5000)
    cols = ", ".join(columns)
    stmt = (
        f"INSERT OR IGNORE INTO {table} ({cols}) SELECT {cols} FROM {stg}"
        if engine.dialect.name == "sqlite"
        else f"INSERT INTO {table} ({cols}) SELECT {cols} FROM {stg} ON CONFLICT {conflict} DO NOTHING"
    )
    with engine.begin() as conn:
        res = conn.execute(text(stmt))
        conn.execute(text(f"DROP TABLE {stg}"))
    return int(res.rowcount or 0)


def load_artifacts_to_db(paths: Paths | None = None, engine: Engine | None = None) -> dict:
    paths = paths or get_paths()
    engine = engine or get_engine(paths=paths)
    init_schema(engine, paths=paths)
    P = paths.processed
    need = ["ev_panel_clean.parquet", "forecasts.parquet", "model_metrics.csv", "demand_risk.parquet", "run_summary.json"]
    missing = [n for n in need if not (P / n).is_file()]
    if missing:
        raise FileNotFoundError(f"Run the pipeline first; missing {missing} in {P}")
    run_id = json.loads((P / "run_summary.json").read_text())["run_at"]
    counts: dict[str, int] = {}

    panel = pd.read_parquet(P / "ev_panel_clean.parquet")
    panel["month_date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d")

    states_df = panel[["state", "region"]].drop_duplicates("state")
    counts["states"] = _insert_ignore(engine, states_df, "states", ["state", "region"], "(state)")

    veh_df = panel[["vehicle_class", "vehicle_category", "vehicle_type"]].drop_duplicates("vehicle_class")
    counts["vehicles"] = _insert_ignore(
        engine, veh_df, "vehicles", ["vehicle_class", "vehicle_category", "vehicle_type"], "(vehicle_class)"
    )

    cal_df = panel[["month_date", "year", "month", "quarter", "month_name"]].drop_duplicates("month_date")
    counts["calendar_months"] = _insert_ignore(
        engine, cal_df, "calendar_months", ["month_date", "year", "month", "quarter", "month_name"], "(month_date)"
    )

    sales_df = panel[panel["units"] > 0][["state", "vehicle_class", "month_date", "units"]].rename(
        columns={"units": "units_sold"}
    )
    counts["ev_sales"] = _insert_ignore(
        engine, sales_df, "ev_sales", ["state", "vehicle_class", "month_date", "units_sold"],
        "(state, vehicle_class, month_date)",
    )

    with engine.begin() as conn:
        for t in ("forecast_results", "model_metrics", "demand_risk"):
            conn.execute(text(f"DELETE FROM {t} WHERE run_id = :r"), {"r": run_id})

    fc = pd.read_parquet(P / "forecasts.parquet")
    f = pd.DataFrame({
        "run_id": run_id,
        "state": fc["state"],
        "vehicle_class": fc["vehicle_class"],
        "forecast_date": pd.to_datetime(fc["date"]).dt.strftime("%Y-%m-%d"),
        "horizon_month": fc["horizon_month"].astype(int),
        "predicted_units": fc["forecast"].astype(float).round(2),
        "model_name": fc["model"],
    })
    f.to_sql("forecast_results", engine, if_exists="append", index=False, chunksize=5000)
    counts["forecast_results"] = len(f)

    mm = pd.read_csv(P / "model_metrics.csv")
    m = pd.DataFrame({
        "run_id": run_id, "model_name": mm["model"], "split_name": mm["split"],
        "mae": mm["MAE"], "rmse": mm["RMSE"], "wape": mm["WAPE"], "rmsse": mm["RMSSE"], "n_rows": mm["n_rows"],
    })
    m.to_sql("model_metrics", engine, if_exists="append", index=False)
    counts["model_metrics"] = len(m)

    r = pd.read_parquet(P / "demand_risk.parquet")
    dr = r[[
        "state", "vehicle_class", "recent_mean_6m", "forecast_mean_12m",
        "forecast_change_pct", "cv_12m", "abc_class", "trend_label", "risk_flag", "risk_score",
    ]].copy()
    dr.insert(0, "run_id", run_id)
    dr.to_sql("demand_risk", engine, if_exists="append", index=False, chunksize=5000)
    counts["demand_risk"] = len(dr)
    log.info("Loaded EV artifacts into %s: %s", engine.dialect.name, counts)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="DemandSense AI (EV) SQL database utility")
    ap.add_argument("--init", action="store_true", help="create tables and views")
    ap.add_argument("--load", action="store_true", help="load EV pipeline artifacts")
    a = ap.parse_args()
    if a.init:
        init_schema()
    if a.load:
        print(load_artifacts_to_db())
    if not (a.init or a.load):
        ap.print_help()


if __name__ == "__main__":
    main()
