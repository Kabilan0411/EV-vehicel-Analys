-- DemandSense AI (India EV) - PostgreSQL 13+ Schema
-- Usage: python -m database.db_connection --init

CREATE TABLE IF NOT EXISTS states (
    state       VARCHAR(60) PRIMARY KEY,
    region      VARCHAR(30) NOT NULL
);

CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_class    VARCHAR(80) PRIMARY KEY,
    vehicle_category VARCHAR(30) NOT NULL,
    vehicle_type     VARCHAR(40) NOT NULL
);

CREATE TABLE IF NOT EXISTS calendar_months (
    month_date   DATE PRIMARY KEY,
    year         SMALLINT NOT NULL,
    month        SMALLINT NOT NULL,
    quarter      SMALLINT NOT NULL,
    month_name   VARCHAR(10) NOT NULL
);

CREATE TABLE IF NOT EXISTS ev_sales (
    state         VARCHAR(60) NOT NULL REFERENCES states (state),
    vehicle_class VARCHAR(80) NOT NULL REFERENCES vehicles (vehicle_class),
    month_date    DATE        NOT NULL REFERENCES calendar_months (month_date),
    units_sold    INTEGER     NOT NULL CHECK (units_sold >= 0),
    PRIMARY KEY (state, vehicle_class, month_date)
);
CREATE INDEX IF NOT EXISTS idx_ev_sales_date  ON ev_sales (month_date);
CREATE INDEX IF NOT EXISTS idx_ev_sales_state ON ev_sales (state, month_date);

CREATE TABLE IF NOT EXISTS forecast_results (
    forecast_id     BIGSERIAL PRIMARY KEY,
    run_id          VARCHAR(40) NOT NULL,
    state           VARCHAR(60) NOT NULL REFERENCES states (state),
    vehicle_class   VARCHAR(80) NOT NULL REFERENCES vehicles (vehicle_class),
    forecast_date   DATE        NOT NULL,
    horizon_month   SMALLINT    NOT NULL CHECK (horizon_month BETWEEN 1 AND 24),
    predicted_units NUMERIC(12, 2) NOT NULL CHECK (predicted_units >= 0),
    model_name      VARCHAR(40) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ev_fc_run ON forecast_results (run_id);

CREATE TABLE IF NOT EXISTS model_metrics (
    metric_id   BIGSERIAL PRIMARY KEY,
    run_id      VARCHAR(40) NOT NULL,
    model_name  VARCHAR(40) NOT NULL,
    split_name  VARCHAR(20) NOT NULL,
    mae         DOUBLE PRECISION,
    rmse        DOUBLE PRECISION,
    wape        DOUBLE PRECISION,
    rmsse       DOUBLE PRECISION,
    n_rows      INTEGER
);

CREATE TABLE IF NOT EXISTS demand_risk (
    run_id              VARCHAR(40) NOT NULL,
    state               VARCHAR(60) NOT NULL REFERENCES states (state),
    vehicle_class       VARCHAR(80) NOT NULL REFERENCES vehicles (vehicle_class),
    recent_mean_6m      DOUBLE PRECISION,
    forecast_mean_12m   DOUBLE PRECISION,
    forecast_change_pct DOUBLE PRECISION,
    cv_12m              DOUBLE PRECISION,
    abc_class           CHAR(1),
    trend_label         VARCHAR(25),
    risk_flag           VARCHAR(80),
    risk_score          DOUBLE PRECISION,
    PRIMARY KEY (run_id, state, vehicle_class)
);

CREATE OR REPLACE VIEW v_state_yearly_sales AS
SELECT s.state, st.region, cm.year, SUM(s.units_sold) AS total_units
FROM ev_sales s
JOIN states st ON st.state = s.state
JOIN calendar_months cm ON cm.month_date = s.month_date
GROUP BY s.state, st.region, cm.year;

CREATE OR REPLACE VIEW v_latest_model_metrics AS
SELECT m.*
FROM model_metrics m
WHERE m.run_id = (SELECT run_id FROM model_metrics ORDER BY metric_id DESC LIMIT 1);
