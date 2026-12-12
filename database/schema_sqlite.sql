-- DemandSense AI (India EV) - SQLite Schema

CREATE TABLE IF NOT EXISTS states (
    state   TEXT PRIMARY KEY,
    region  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_class    TEXT PRIMARY KEY,
    vehicle_category TEXT NOT NULL,
    vehicle_type     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calendar_months (
    month_date TEXT PRIMARY KEY,
    year       INTEGER NOT NULL,
    month      INTEGER NOT NULL,
    quarter    INTEGER NOT NULL,
    month_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ev_sales (
    state         TEXT NOT NULL REFERENCES states (state),
    vehicle_class TEXT NOT NULL REFERENCES vehicles (vehicle_class),
    month_date    TEXT NOT NULL REFERENCES calendar_months (month_date),
    units_sold    INTEGER NOT NULL CHECK (units_sold >= 0),
    PRIMARY KEY (state, vehicle_class, month_date)
);
CREATE INDEX IF NOT EXISTS idx_ev_sales_date  ON ev_sales (month_date);
CREATE INDEX IF NOT EXISTS idx_ev_sales_state ON ev_sales (state, month_date);

CREATE TABLE IF NOT EXISTS forecast_results (
    forecast_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    state           TEXT NOT NULL REFERENCES states (state),
    vehicle_class   TEXT NOT NULL REFERENCES vehicles (vehicle_class),
    forecast_date   TEXT NOT NULL,
    horizon_month   INTEGER NOT NULL CHECK (horizon_month BETWEEN 1 AND 24),
    predicted_units REAL NOT NULL CHECK (predicted_units >= 0),
    model_name      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ev_fc_run ON forecast_results (run_id);

CREATE TABLE IF NOT EXISTS model_metrics (
    metric_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL,
    model_name TEXT NOT NULL,
    split_name TEXT NOT NULL,
    mae        REAL,
    rmse       REAL,
    wape       REAL,
    rmsse      REAL,
    n_rows     INTEGER
);

CREATE TABLE IF NOT EXISTS demand_risk (
    run_id              TEXT NOT NULL,
    state               TEXT NOT NULL REFERENCES states (state),
    vehicle_class       TEXT NOT NULL REFERENCES vehicles (vehicle_class),
    recent_mean_6m      REAL,
    forecast_mean_12m   REAL,
    forecast_change_pct REAL,
    cv_12m              REAL,
    abc_class           TEXT,
    trend_label         TEXT,
    risk_flag           TEXT,
    risk_score          REAL,
    PRIMARY KEY (run_id, state, vehicle_class)
);

CREATE VIEW IF NOT EXISTS v_state_yearly_sales AS
SELECT s.state, st.region, cm.year, SUM(s.units_sold) AS total_units
FROM ev_sales s
JOIN states st ON st.state = s.state
JOIN calendar_months cm ON cm.month_date = s.month_date
GROUP BY s.state, st.region, cm.year;

CREATE VIEW IF NOT EXISTS v_latest_model_metrics AS
SELECT m.*
FROM model_metrics m
WHERE m.run_id = (SELECT run_id FROM model_metrics ORDER BY metric_id DESC LIMIT 1);
