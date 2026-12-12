# DemandSense AI — India EV Sales Analytics & Forecasting Platform

End-to-end **India Electric Vehicle (EV) Demand Analytics, Statistical Profiling, 6-Month Machine Learning Forecasting, SQL, Excel & Power BI Platform** built on `EV_Dataset.csv`.

## Technology Stack
- **Python**: Modular pipeline (`src/`), CLI (`run_pipeline.py`), FastAPI service (`api/main.py`), Pytest suite (`tests/`)
- **Statistics**: Descriptive statistics, Tukey IQR outlier detection, D'Agostino-Pearson normality test, Spearman adoption trend test, Kruskal-Wallis group tests (`Vehicle_Category`, `Region`), ADF stationarity & 12-month seasonal decomposition (`statsmodels`, `scipy`)
- **Machine Learning & Explainability**: Direct leakage-safe monthly forecasting (`MIN_LAG = 6`) comparing Seasonal Naive (12m), Moving Average (6m), Linear Regression, Random Forest, XGBoost, and LightGBM, plus SHAP TreeExplainer
- **Streamlit**: 10-page interactive web dashboard (`app.py`, `dashboard/`)
- **SQL**: Automated local SQLite analytical database (`database/ev_demandsense.db`) + PostgreSQL 13+ support (`database/schema.sql`, `database/sample_queries.sql`)
- **Excel**: Multi-sheet formatted workbook (`reports/EV_Demand_Analytics_Report.xlsx`)
- **Power BI**: Star-schema CSV exports (`powerbi/dim_*.csv`, `powerbi/fact_*.csv`) + ready-to-use DAX measures (`powerbi/DAX_Measures.dax`)

## Quick Start (Windows PowerShell)
```powershell
# Run full pipeline: cleaning, EDA, statistics, ML, SHAP, 12m forecast, risk, SQLite, Excel & Power BI
.venv312\Scripts\python.exe run_pipeline.py --n-series 500

# Launch Streamlit dashboard
.venv312\Scripts\streamlit.exe run app.py

# Launch FastAPI service (docs at http://127.0.0.1:8000/docs)
https://ev-vehicel-analys-euamu5mtg8ujzsjrr2kfe4.streamlit.app

# Run tests
.venv312\Scripts\python.exe -m pytest -q
```

## Project Layout
```text
app.py                      Streamlit dashboard entry point (10 pages)
run_pipeline.py             End-to-end CLI pipeline
src/                        config, data_loader, data_cleaning, eda, statistical_analysis,
                            feature_engineering, forecasting, model_training, model_evaluation,
                            demand_risk, exports, visualization, pipeline
dashboard/                  Modular Streamlit pages + SQL/Excel/Power BI hub
api/main.py                 FastAPI REST service
database/                   schema_sqlite.sql, schema.sql, db_connection.py, sample_queries.sql
powerbi/                    Generated star-schema CSVs, DAX_Measures.dax, README.md
reports/                    Generated EV_Demand_Analytics_Report.xlsx, metrics, SHAP plots
tests/                      Pytest suite covering loader, cleaning, leakage, stats, ML, API, DB & exports
```
