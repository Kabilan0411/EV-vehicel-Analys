"""SQL Explorer, Excel Workbook, Power BI Star-Schema & Image License Credits Hub."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard import common as C
from database.db_connection import get_engine, run_query
from src.config import PROJECT_ROOT, get_paths
from src.exports import DAX_MEASURES, POWERBI_README

PRESET_QUERIES = {
    "Top 10 States by Total EV Sales": (
        "SELECT s.state, st.region, SUM(s.units_sold) AS total_ev_units "
        "FROM ev_sales s JOIN states st ON st.state = s.state "
        "GROUP BY s.state, st.region ORDER BY total_ev_units DESC LIMIT 10;"
    ),
    "Yearly EV Growth & YoY %": (
        "WITH yr AS (SELECT cm.year, SUM(s.units_sold) AS units FROM ev_sales s "
        "JOIN calendar_months cm ON cm.month_date = s.month_date GROUP BY cm.year) "
        "SELECT year, units, LAG(units) OVER (ORDER BY year) AS prev_year, "
        "ROUND((units - LAG(units) OVER (ORDER BY year)) * 100.0 / NULLIF(LAG(units) OVER (ORDER BY year), 0), 2) AS yoy_pct "
        "FROM yr ORDER BY year;"
    ),
    "EV Share by Vehicle Category": (
        "SELECT v.vehicle_category, SUM(s.units_sold) AS units, "
        "ROUND(SUM(s.units_sold) * 100.0 / SUM(SUM(s.units_sold)) OVER (), 2) AS share_pct "
        "FROM ev_sales s JOIN vehicles v ON v.vehicle_class = s.vehicle_class "
        "GROUP BY v.vehicle_category ORDER BY units DESC;"
    ),
    "6-Month Forecast by State": (
        "SELECT state, ROUND(SUM(predicted_units), 0) AS forecast_6m_units "
        "FROM forecast_results GROUP BY state ORDER BY forecast_6m_units DESC LIMIT 15;"
    ),
    "Top EV Surge Alerts": (
        "SELECT state, vehicle_class, abc_class, ROUND(recent_mean_6m, 1) AS recent_6m_avg, "
        "ROUND(forecast_mean_12m, 1) AS forecast_6m_avg, ROUND(forecast_change_pct, 1) AS change_pct "
        "FROM demand_risk WHERE risk_flag LIKE 'Demand surge%' ORDER BY risk_score DESC LIMIT 20;"
    ),
    "ML Model Benchmarks": (
        "SELECT model_name, split_name, ROUND(mae, 2) AS mae, ROUND(rmse, 2) AS rmse, "
        "ROUND(wape, 4) AS wape, ROUND(rmsse, 3) AS rmsse FROM v_latest_model_metrics ORDER BY split_name, wape;"
    ),
}


def render() -> None:
    C.hero_header(
        "SQL, Excel & Power BI Hub",
        "Query SQLite/PostgreSQL live, download formatted Excel workbooks, and connect Power BI star schemas.",
        badge="BI & DATA EXPORTS",
        icon_name="database",
        image_file="texture_metal.webp",
    )
    paths = get_paths()

    tab_sql, tab_xl, tab_pbi, tab_cred = st.tabs([
        "SQL Explorer (SQLite / PostgreSQL)",
        "Excel Report (.xlsx)",
        "Power BI Star Schema",
        "Photography Credits & Licenses",
    ])

    with tab_sql:
        db_file = paths.database / "ev_demandsense.db"
        if not db_file.is_file():
            st.warning("Database is not populated yet. Run the pipeline in **Data Setup** first.")
        else:
            C.section_header("Interactive Analytical SQL Console", icon_name="terminal")
            st.caption(f"Connected to `{db_file}` (SQLite) — PostgreSQL also supported via `DATABASE_URL` in `.env`.")
            choice = st.selectbox("Choose a preset SQL query", list(PRESET_QUERIES), key="sql_preset")
            sql_text = st.text_area("SQL Query (read-only SELECT)", value=PRESET_QUERIES[choice], height=120, key="sql_txt")
            if st.button("Run SQL Query", type="primary", key="sql_run"):
                clean = sql_text.strip().lstrip("(").lower()
                if not (clean.startswith("select") or clean.startswith("with")):
                    st.error("Only SELECT / WITH read queries are permitted here.")
                else:
                    try:
                        res = run_query(sql_text, engine=get_engine(paths=paths), paths=paths)
                        st.dataframe(res, hide_index=True, width="stretch")
                        C.csv_download(res, "Download Query Result CSV", "sql_query_result.csv", "sql_dl")
                    except Exception as exc:
                        st.error(f"SQL Error: {exc}")

    with tab_xl:
        xlsx_path = paths.reports / "EV_Demand_Analytics_Report.xlsx"
        if xlsx_path.is_file():
            C.section_header("Formatted Multi-Sheet Excel Workbook", icon_name="file-spreadsheet", color="#00A86B")
            st.success(f"Excel workbook ready: `{xlsx_path}` ({xlsx_path.stat().st_size / 1024:.1f} KB)")
            st.download_button(
                "Download EV_Demand_Analytics_Report.xlsx",
                data=xlsx_path.read_bytes(),
                file_name="EV_Demand_Analytics_Report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="xl_dl",
            )
            st.markdown(
                "Included sheets: `Executive_Summary`, `State_Rankings`, `Category_Yearly`, "
                "`Statistical_Profile`, `Model_Metrics`, `Forecast_6M`, `Demand_Risk_ABC`, `SHAP_Drivers`."
            )
        else:
            st.warning("Excel workbook not generated yet. Run the pipeline in **Data Setup**.")

    with tab_pbi:
        pbi_files = sorted(paths.powerbi.glob("*.csv")) if paths.powerbi.is_dir() else []
        if not pbi_files:
            st.warning("Power BI export files not generated yet. Run the pipeline in **Data Setup**.")
        else:
            C.section_header("Power BI Star-Schema Tables & DAX", icon_name="pie-chart", color="#FFD700")
            st.success(f"Power BI star-schema folder ready: `{paths.powerbi}` ({len(pbi_files)} CSV tables + DAX)")
            rows = [{"file": f.name, "size_kb": round(f.stat().st_size / 1024, 1)} for f in pbi_files]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.subheader("DAX Measures (`powerbi/DAX_Measures.dax`)")
            st.code(DAX_MEASURES, language="sql")
            st.subheader("Power BI Setup Guide")
            st.markdown(POWERBI_README)

    with tab_cred:
        C.section_header("Verified Automotive Photography Credits", icon_name="camera", color="#C0C0C0")
        cred_file = PROJECT_ROOT / "assets" / "image_credits.json"
        if cred_file.is_file():
            creds = json.loads(cred_file.read_text(encoding="utf-8"))
            st.dataframe(
                pd.DataFrame(creds)[["file", "description", "photographer", "license", "source_url", "width", "height", "size_kb"]],
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Image credits manifest not found.")
