# DemandSense AI — India EV Sales Analytics & Forecasting Report

## 1. Executive Summary
This project is an end-to-end **India Electric Vehicle (EV) Demand Analytics & Forecasting Platform** built on `EV_Dataset.csv` using **Python, Statistics, Machine Learning (SHAP), Streamlit, SQL (SQLite / PostgreSQL), Excel, and Power BI**.

- **Dataset scope**: `96,845` raw rows balanced into `212,960` monthly observations (`121` months from `2014-01-01` to `2024-01-01`) across `34` states/UTs (`6` regions), `5` vehicle categories, `12` vehicle types, and `73` vehicle classes (`482` active `State × Vehicle_Class` series; `3,593,811` total EV units sold).
- **Pipeline execution**: Completed end-to-end in `18.8s` (`run_pipeline.py --n-series 500`), passing all leakage checks (`MIN_LAG = 6` months).

## 2. Statistical Findings (`stats_summary.json`)
- **Monthly totals**: Median `10,087.0` units vs Mean `29,700.9` units (IQR `4,004.0`–`28,146.0`, skewness `1.63`, CV `1.45`); D'Agostino-Pearson normality test rejects normality (`p = 4.42e-09`), confirming strong right-skewness from rapid post-2021 EV adoption.
- **Adoption trend**: Spearman rank correlation against time is strongly positive (`rho = 0.9373`, `p = 2.70e-56`).
- **Category & regional differences**: Kruskal-Wallis H-tests confirm highly significant differences across `Vehicle_Category` (`H = 40,946.78`, `p = 0.0`) and `Region` (`H = 1,534.23`, `p = 0.0`).

## 3. Machine Learning Benchmarks (`reports/model_metrics.csv`)
Chronological splits: Train (`2014-01-01` to `2023-01-01`, `40,970` rows), Validation (`2023-02-01` to `2023-07-01`, `2,892` rows), Test (`2023-08-01` to `2024-01-01`, `2,892` rows).

| Model | Val WAPE | Test WAPE | Test MAE |
|---|---:|---:|---:|
| Moving Average (6m) | 0.2871 | 0.2377 | 68.24 |
| Naive (last year) | 0.4549 | 0.3454 | 99.16 |
| **Linear Regression** *(selected)* | **0.3537** | **0.3047** | **87.48** |
| LightGBM | 0.3677 | 0.4286 | 123.06 |
| Random Forest | 0.3794 | 0.4221 | 121.20 |
| XGBoost | 0.4037 | 0.4828 | 138.63 |

*Note*: Linear Regression outperformed all tree models out-of-sample because tree leaves clamp at historical training maxima during steep EV growth, while `Moving Average (6m)` uses the most recent 6 months immediately before the split boundary.

## 4. Delivered Outputs Across Requested Technologies
- **Python**: `src/` modules, `run_pipeline.py`, `api/main.py`
- **Statistics**: `src/statistical_analysis.py`, `src/forecasting.py` (ADF + 12m decomposition), `data/processed/stats_summary.json`
- **Machine Learning & SHAP**: `models/best_model.joblib`, `data/processed/forecasts.parquet`, `reports/shap_*.png`, `data/processed/shap_importance.csv`
- **Streamlit**: `app.py` + 10 interactive modules in `dashboard/`
- **SQL**: `database/ev_demandsense.db` (SQLite), `database/schema.sql` (PostgreSQL), `database/sample_queries.sql`
- **Excel**: `reports/EV_Demand_Analytics_Report.xlsx` (8 formatted sheets)
- **Power BI**: `powerbi/` star-schema CSVs (`dim_state.csv`, `dim_vehicle.csv`, `dim_date.csv`, `fact_ev_sales.csv`, `fact_ev_forecast.csv`, `fact_demand_risk.csv`, `fact_model_metrics.csv`) + `powerbi/DAX_Measures.dax`
