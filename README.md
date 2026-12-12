# DemandSense AI — Indian EV Demand Forecasting & Market Intelligence

**End-to-End Data Science | Machine Learning | Statistical Analysis | Business Intelligence**

DemandSense AI is an end-to-end data science and predictive analytics platform designed to analyze India's electric vehicle (EV) market, identify regional adoption patterns, evaluate market trends, and forecast future EV demand using machine learning.

The platform integrates statistical analysis, explainable AI, automated data pipelines, SQL analytics, interactive dashboards, and business intelligence reporting to support data-driven decision-making in the Indian electric mobility sector.

## Live Demo

[Launch DemandSense AI](https://ev-vehicel-analys-euamu5mtg8ujzsjrr2kfe4.streamlit.app)

## Business Objectives

- Understand historical EV sales and adoption trends across India.
- Identify high-demand states and vehicle categories.
- Forecast future EV sales using machine learning.
- Identify regional demand patterns and potential market risks.
- Explain model predictions using explainable AI.
- Support strategic planning for automobile manufacturers, policymakers, and business analysts.

## Dataset Overview

| Attribute | Details |
|---|---|
| Dataset | EV_Dataset.csv |
| Domain | Electric Vehicle Sales |
| Geographic Coverage | India |
| Total Records | 96,845 |
| States & Union Territories | 34 |
| Historical Period | 2014 – January 2024 |
| Target Variable | EV_Sales_Quantity |
| Data Format | CSV |

## Key Features

### 1. Data Cleaning & Preprocessing

- Automated data ingestion and validation.
- Missing value and duplicate handling.
- Date transformation and feature preparation.
- Data quality assessment.
- Monthly sales aggregation.

### 2. Exploratory Data Analysis

- National and state-wise EV sales analysis.
- Monthly and yearly market growth trends.
- Vehicle category and vehicle type analysis.
- Regional demand distribution.
- Seasonal sales pattern identification.

### 3. Advanced Statistical Analysis

- Descriptive statistical profiling.
- Tukey IQR-based outlier detection.
- D'Agostino-Pearson normality testing.
- Spearman correlation and adoption trend analysis.
- Kruskal-Wallis hypothesis testing.
- Augmented Dickey-Fuller stationarity testing.
- Seasonal decomposition.

### 4. Machine Learning & Demand Forecasting

Implemented a leakage-safe forecasting framework to compare baseline, regression, and ensemble machine learning models.

**Models implemented:**

- Seasonal Naive
- Moving Average
- Linear Regression
- Random Forest
- XGBoost
- LightGBM

The forecasting pipeline uses historical demand patterns and lag-based features to estimate future monthly EV sales while preventing future information from leaking into model inputs.

### 5. Explainable AI

Integrated SHAP (SHapley Additive exPlanations) to interpret tree-based model predictions and understand the influence of individual features on EV demand forecasts.

### 6. Market Intelligence & Demand Risk Analysis

- Regional market performance assessment.
- Demand risk identification.
- Vehicle category performance comparison.
- Historical growth pattern analysis.
- Data-driven market recommendations.

### 7. Interactive Analytics Dashboard

Developed a 10-page interactive Streamlit application providing access to historical analytics, statistical insights, machine learning forecasts, model evaluation, and business intelligence reports.

The interface features a modern automotive-inspired visual design with interactive charts, filters, and KPI visualizations.

### 8. SQL & Database Integration

- Automated SQLite analytical database.
- PostgreSQL-compatible database schema.
- Structured analytical queries.
- SQL-based market intelligence and reporting.

### 9. Excel & Power BI Integration

- Automated multi-sheet Excel analytics reports.
- Power BI-ready star-schema data exports.
- Fact and dimension tables.
- Reusable DAX measures for business intelligence reporting.

### 10. API & Automated Testing

- FastAPI-based REST service.
- Modular and reusable Python architecture.
- Automated end-to-end processing pipeline.
- Pytest-based testing for data validation, forecasting, leakage prevention, API functionality, database operations, and report exports.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy |
| Statistical Analysis | SciPy, Statsmodels |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Explainable AI | SHAP |
| Dashboard | Streamlit |
| API | FastAPI |
| Database | SQLite, PostgreSQL |
| Business Intelligence | Power BI, DAX, Microsoft Excel |
| Testing | Pytest |
| Development | VS Code, Git, GitHub |

## Project Workflow

1. Data Collection & Validation
2. Data Cleaning & Preprocessing
3. Exploratory Data Analysis
4. Statistical Analysis
5. Feature Engineering
6. Machine Learning Model Training
7. Model Evaluation & Comparison
8. Explainable AI
9. Demand Forecasting
10. Market Risk Analysis
11. SQL Database Integration
12. Excel & Power BI Reporting
13. Interactive Dashboard & API

## Project Structure

| File / Directory | Description |
|---|---|
| app.py | Streamlit dashboard entry point |
| run_pipeline.py | Automated end-to-end data science pipeline |
| src/ | Data processing, statistics, ML and forecasting modules |
| dashboard/ | Interactive dashboard pages |
| api/ | FastAPI REST service |
| database/ | Database schemas and analytical SQL queries |
| powerbi/ | Star-schema datasets and DAX measures |
| reports/ | Excel reports, evaluation metrics and SHAP visualizations |
| tests/ | Automated testing suite |

## Getting Started

Run the complete data science pipeline:

`.venv312\Scripts\python.exe run_pipeline.py --n-series 500`

Launch the interactive dashboard:

`.venv312\Scripts\streamlit.exe run app.py`

Launch the FastAPI service:

`.venv312\Scripts\python.exe -m uvicorn api.main:app --reload`

API documentation:

(https://ev-vehicel-analys-euamu5mtg8ujzsjrr2kfe4.streamlit.app/)

Run automated tests:

`.venv312\Scripts\python.exe -m pytest -q`

## Real-World Applications

| Stakeholder | Application |
|---|---|
| EV Manufacturers | Market demand forecasting and production planning |
| Automobile Dealers | Regional demand assessment and inventory planning |
| Government Agencies | EV adoption analysis and policy planning |
| Business Analysts | Market intelligence and growth assessment |
| Charging Infrastructure Providers | Preliminary regional demand assessment |

## Project Limitations

- Forecast reliability depends on historical data quality and coverage.
- The dataset contains historical sales through January 2024.
- Forecasts represent statistical estimates rather than guaranteed future outcomes.
- Charging infrastructure planning requires additional location, capacity, and utilization data.

## Future Enhancements

- Integration of recent EV registration data.
- Real-time data ingestion from verified sources.
- Geospatial demand intelligence.
- Charging infrastructure demand analysis.
- Automated model retraining and performance monitoring.

## Author

**M Kabilan**

Computer Science Engineering Graduate | Aspiring Data Scientist

**Areas of Interest:** Data Science, Machine Learning, Predictive Analytics, Statistical Analysis and Business Intelligence.

---

*Transforming electric mobility data into actionable market intelligence through Data Science and Artificial Intelligence.*
