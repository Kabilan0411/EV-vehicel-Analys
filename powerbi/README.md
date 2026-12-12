# Power BI Integration Guide (Star Schema)

1. Open **Power BI Desktop** -> **Get Data** -> **Text/CSV** and load all CSV files from `powerbi/`:
   - `dim_state.csv` (Dimension: State & Region)
   - `dim_vehicle.csv` (Dimension: Vehicle Class, Category, Type)
   - `dim_date.csv` (Dimension: Observed + 12M Forecast Calendar)
   - `fact_ev_sales.csv` (Fact: Historical monthly EV sales)
   - `fact_ev_forecast.csv` (Fact: 12-month ML forecast)
   - `fact_demand_risk.csv` (Fact: ABC & surge/slowdown alerts)
   - `fact_model_metrics.csv` (ML benchmark table)
2. In **Model view**, verify 1-to-many relationships:
   - `dim_date[date]` -> `fact_ev_sales[date]` & `fact_ev_forecast[date]`
   - `dim_state[state]` -> `fact_ev_sales[state]`, `fact_ev_forecast[state]`, `fact_demand_risk[state]`
   - `dim_vehicle[vehicle_class]` -> `fact_ev_sales[vehicle_class]`, `fact_ev_forecast[vehicle_class]`, `fact_demand_risk[vehicle_class]`
3. Mark `dim_date` as the Date Table (`date` column) and paste measures from `DAX_Measures.dax`.
