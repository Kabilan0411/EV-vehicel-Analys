-- DemandSense AI (India EV) - Analytical SQL Queries (SQLite & PostgreSQL compatible)

-- 1. Top 10 States by Total EV Sales
SELECT s.state, st.region, SUM(s.units_sold) AS total_ev_units
FROM ev_sales s
JOIN states st ON st.state = s.state
GROUP BY s.state, st.region
ORDER BY total_ev_units DESC
LIMIT 10;

-- 2. Yearly EV Adoption & YoY Growth % (Window Function)
WITH yr AS (
    SELECT cm.year, SUM(s.units_sold) AS units
    FROM ev_sales s
    JOIN calendar_months cm ON cm.month_date = s.month_date
    GROUP BY cm.year
)
SELECT year,
       units,
       LAG(units) OVER (ORDER BY year) AS prev_year_units,
       ROUND((units - LAG(units) OVER (ORDER BY year)) * 100.0 / NULLIF(LAG(units) OVER (ORDER BY year), 0), 2) AS yoy_growth_pct
FROM yr
ORDER BY year;

-- 3. EV Sales Share by Vehicle Category
SELECT v.vehicle_category,
       SUM(s.units_sold) AS units,
       ROUND(SUM(s.units_sold) * 100.0 / SUM(SUM(s.units_sold)) OVER (), 2) AS share_pct
FROM ev_sales s
JOIN vehicles v ON v.vehicle_class = s.vehicle_class
GROUP BY v.vehicle_category
ORDER BY units DESC;

-- 4. Regional EV Performance Summary
SELECT st.region,
       COUNT(DISTINCT s.state) AS active_states,
       SUM(s.units_sold) AS total_units
FROM ev_sales s
JOIN states st ON st.state = s.state
GROUP BY st.region
ORDER BY total_units DESC;

-- 5. Next 12-Month Forecast Totals by State (Latest Run)
SELECT f.state, ROUND(SUM(f.predicted_units), 0) AS forecast_12m_units
FROM forecast_results f
WHERE f.run_id = (SELECT run_id FROM forecast_results ORDER BY forecast_id DESC LIMIT 1)
GROUP BY f.state
ORDER BY forecast_12m_units DESC
LIMIT 15;

-- 6. High-Priority EV Surge Watchlist (ABC Class A / B)
SELECT state, vehicle_class, abc_class,
       ROUND(recent_mean_6m, 1) AS recent_monthly_avg,
       ROUND(forecast_mean_12m, 1) AS forecast_monthly_avg,
       ROUND(forecast_change_pct, 1) AS change_pct,
       risk_flag
FROM demand_risk
WHERE risk_flag LIKE 'Demand surge%'
  AND run_id = (SELECT run_id FROM demand_risk ORDER BY risk_score DESC LIMIT 1)
ORDER BY risk_score DESC
LIMIT 20;

-- 7. ML Model Comparison (Latest Run)
SELECT model_name, split_name,
       ROUND(mae, 2) AS mae, ROUND(rmse, 2) AS rmse,
       ROUND(wape, 4) AS wape, ROUND(rmsse, 3) AS rmsse
FROM v_latest_model_metrics
ORDER BY split_name, wape;
