"""End-to-end integration test: pipeline -> Excel -> Power BI -> SQLite -> FastAPI -> Streamlit."""
from __future__ import annotations

import zipfile

from fastapi.testclient import TestClient

from api.main import app
from database.db_connection import get_engine, run_query
from src.pipeline import run_all


def test_end_to_end_pipeline_api_exports_db(ev_home, monkeypatch):
    monkeypatch.setenv("DEMANDSENSE_HOME", str(ev_home.home))
    res = run_all(home=ev_home.home, n_series=6, fast=True, with_db=True, with_exports=True)
    assert res["best"]["model"] in {"Linear Regression", "Random Forest", "XGBoost", "LightGBM"}

    # Verify Excel workbook is a valid multi-sheet OOXML file
    xlsx = ev_home.reports / "EV_Demand_Analytics_Report.xlsx"
    assert xlsx.is_file()
    with zipfile.ZipFile(xlsx) as zf:
        assert "xl/workbook.xml" in zf.namelist()
        assert "xl/worksheets/sheet5.xml" in zf.namelist()

    # Verify Power BI star-schema CSVs & DAX
    for fname in ("dim_state.csv", "dim_vehicle.csv", "dim_date.csv", "fact_ev_sales.csv",
                  "fact_ev_forecast.csv", "fact_demand_risk.csv", "DAX_Measures.dax"):
        assert (ev_home.powerbi / fname).is_file()

    # Verify SQLite database queries
    eng = get_engine(paths=ev_home)
    df_sql = run_query("SELECT COUNT(*) AS n FROM ev_sales", engine=eng, paths=ev_home)
    assert int(df_sql["n"].iloc[0]) > 0

    # Verify FastAPI endpoints
    client = TestClient(app)
    assert client.get("/health").json()["artifacts_ready"] is True
    assert client.get("/dataset/info").status_code == 200
    assert client.get("/sales/summary?freq=M").status_code == 200
    assert client.get("/forecast?horizon=6&aggregate=true").status_code == 200
    assert client.get("/demand/risk?limit=5").status_code == 200
    alloc = client.post(
        "/demand/allocation",
        json=[{"state": "Maharashtra", "vehicle_class": "M-CYCLE/SCOOTER", "allocated_units": 50, "lead_time_months": 2}],
    )
    assert alloc.status_code == 200
    assert alloc.json()["n_rows"] == 1

    # Verify Streamlit app renders across all pages without exceptions
    from streamlit.testing.v1 import AppTest
    from src.config import PROJECT_ROOT
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    for p in list(at.sidebar.radio[0].options):
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"Streamlit page '{p}' raised: {at.exception}"
