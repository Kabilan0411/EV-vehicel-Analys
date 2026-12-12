"""Excel (.xlsx) and Power BI star-schema export builders (zero external deps)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from src.config import Paths, get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lightweight OOXML (.xlsx) multi-sheet writer
# ---------------------------------------------------------------------------
def _col_letter(idx: int) -> str:
    res = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        res = chr(65 + rem) + res
    return res


def _sheet_xml(df: pd.DataFrame) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        "<sheetData>",
    ]
    # Header row (style s="1" = bold header)
    lines.append('<row r="1">')
    for j, col in enumerate(df.columns, start=1):
        ref = f"{_col_letter(j)}1"
        lines.append(f'<c r="{ref}" t="inlineStr" s="1"><is><t>{escape(str(col))}</t></is></c>')
    lines.append("</row>")

    # Data rows
    for i, row in enumerate(df.itertuples(index=False, name=None), start=2):
        lines.append(f'<row r="{i}">')
        for j, val in enumerate(row, start=1):
            ref = f"{_col_letter(j)}{i}"
            if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
                continue
            if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
                num = float(val)
                if np.isfinite(num):
                    s_val = str(int(val)) if isinstance(val, (int, np.integer)) else f"{num:.4f}".rstrip("0").rstrip(".")
                    lines.append(f'<c r="{ref}"><v>{s_val}</v></c>')
            else:
                txt = escape(str(val))
                lines.append(f'<c r="{ref}" t="inlineStr"><is><t>{txt}</t></is></c>')
        lines.append("</row>")
    lines.append("</sheetData></worksheet>")
    return "".join(lines)


def write_xlsx_workbook(sheets: dict[str, pd.DataFrame], path: Path) -> Path:
    """Write a clean multi-sheet Excel .xlsx workbook using Python's stdlib zipfile."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_names = [name[:31] for name in sheets.keys()]

    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        *[f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
          for i in range(1, len(clean_names) + 1)],
        "</Types>",
    ]
    rels_root = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    wb_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        *[f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
          for i in range(1, len(clean_names) + 1)],
        f'<Relationship Id="rId{len(clean_names) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        "</Relationships>",
    ]
    workbook_xml = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>',
        *[f'<sheet name="{escape(n)}" sheetId="{i}" r:id="rId{i}"/>' for i, n in enumerate(clean_names, start=1)],
        "</sheets></workbook>",
    ]
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>'
        '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1E3A8A"/></patternFill></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>'
        "</styleSheet>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", rels_root)
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(wb_rels))
        zf.writestr("xl/workbook.xml", "".join(workbook_xml))
        zf.writestr("xl/styles.xml", styles_xml)
        for i, (_, df) in enumerate(sheets.items(), start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _sheet_xml(df))
    return path


def export_excel_report(paths: Paths) -> Path:
    """Build ``reports/EV_Demand_Analytics_Report.xlsx`` from processed artifacts."""
    P = paths.processed
    info = json.loads((P / "dataset_info.json").read_text())
    summary = json.loads((P / "run_summary.json").read_text())
    stats_rep = json.loads((P / "stats_summary.json").read_text())

    exec_rows = [
        {"Metric": "Dataset", "Value": info["dataset"]},
        {"Metric": "Date Range", "Value": f"{info['first_date']} to {info['last_date']} ({info['n_months']} months)"},
        {"Metric": "Total EV Units Sold", "Value": info["total_units"]},
        {"Metric": "States / UTs Covered", "Value": info["n_states"]},
        {"Metric": "Active (State, Vehicle_Class) Series", "Value": info["n_series_active"]},
        {"Metric": "Winning ML Model", "Value": summary["best_model"]["model"]},
        {"Metric": "Winning Validation WAPE", "Value": round(summary["best_model"]["value"], 4)},
        {"Metric": "Best Baseline WAPE", "Value": round(summary["best_model"]["best_baseline_value"], 4)},
        {"Metric": "Beats Baselines", "Value": str(summary["best_model"]["beats_baselines"])},
        {"Metric": "Spearman Adoption Trend rho", "Value": stats_rep["spearman_adoption_trend"]["rho"]},
        {"Metric": "Kruskal-Wallis Category H-stat", "Value": stats_rep["kruskal_by_vehicle_category"]["h_stat"]},
    ]

    state_df = pd.read_parquet(P / "agg_state.parquet")
    cat_df = pd.read_parquet(P / "agg_category_year.parquet")
    metrics_df = pd.read_csv(P / "model_metrics.csv")
    fc_df = pd.read_parquet(P / "forecasts.parquet")
    fc_df["date"] = pd.to_datetime(fc_df["date"]).dt.strftime("%Y-%m-%d")
    risk_df = pd.read_parquet(P / "demand_risk.parquet")

    stat_rows = [{"metric": k, "value": v} for k, v in stats_rep["monthly_totals_stats"].items()]
    sheets = {
        "Executive_Summary": pd.DataFrame(exec_rows),
        "State_Rankings": state_df,
        "Category_Yearly": cat_df,
        "Statistical_Profile": pd.DataFrame(stat_rows),
        "Model_Metrics": metrics_df,
        "Forecast_6M": fc_df,
        "Demand_Risk_ABC": risk_df,
    }
    shap_path = P / "shap_importance.csv"
    if shap_path.is_file():
        sheets["SHAP_Drivers"] = pd.read_csv(shap_path)

    out_path = paths.reports / "EV_Demand_Analytics_Report.xlsx"
    write_xlsx_workbook(sheets, out_path)
    log.info("Exported Excel report to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Power BI Star-Schema + DAX bundle
# ---------------------------------------------------------------------------
DAX_MEASURES = """// DemandSense AI - Power BI DAX Measures
// Paste into a dedicated `_Measures` table in Power BI Desktop

Total EV Sales = SUM(fact_ev_sales[units])

Forecast 12M Units = SUM(fact_ev_forecast[forecast_units])

Active States = DISTINCTCOUNT(fact_ev_sales[state])

YoY EV Growth % =
VAR CurrSales = [Total EV Sales]
VAR PrevSales = CALCULATE([Total EV Sales], DATEADD(dim_date[date], -1, YEAR))
RETURN DIVIDE(CurrSales - PrevSales, PrevSales)

MoM EV Growth % =
VAR CurrSales = [Total EV Sales]
VAR PrevSales = CALCULATE([Total EV Sales], DATEADD(dim_date[date], -1, MONTH))
RETURN DIVIDE(CurrSales - PrevSales, PrevSales)

2-Wheeler Share % =
DIVIDE(
    CALCULATE([Total EV Sales], dim_vehicle[vehicle_category] = "2-Wheelers"),
    [Total EV Sales]
)

4-Wheeler Share % =
DIVIDE(
    CALCULATE([Total EV Sales], dim_vehicle[vehicle_category] = "4-Wheelers"),
    [Total EV Sales]
)

Surge Alert Count =
COUNTROWS(FILTER(fact_demand_risk, LEFT(fact_demand_risk[risk_flag], 12) = "Demand surge"))
"""

POWERBI_README = """# Power BI Integration Guide (Star Schema)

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
"""


def export_powerbi_bundle(paths: Paths) -> Path:
    """Export star-schema CSVs and DAX measures into ``powerbi/``."""
    P = paths.processed
    B = paths.powerbi
    B.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(P / "ev_panel_clean.parquet")
    state_df = pd.read_parquet(P / "agg_state.parquet")
    fc_df = pd.read_parquet(P / "forecasts.parquet")
    risk_df = pd.read_parquet(P / "demand_risk.parquet")
    metrics_df = pd.read_csv(P / "model_metrics.csv")

    state_df.to_csv(B / "dim_state.csv", index=False)

    dim_vehicle = (
        panel[["vehicle_class", "vehicle_category", "vehicle_type"]]
        .drop_duplicates("vehicle_class")
        .sort_values(["vehicle_category", "vehicle_class"])
    )
    dim_vehicle.to_csv(B / "dim_vehicle.csv", index=False)

    obs_dates = pd.to_datetime(panel["date"].unique())
    fut_dates = pd.to_datetime(fc_df["date"].unique())
    all_dates = pd.DataFrame({"date": sorted(set(obs_dates) | set(fut_dates))})
    all_dates["year"] = all_dates["date"].dt.year
    all_dates["quarter"] = all_dates["date"].dt.quarter
    all_dates["month"] = all_dates["date"].dt.month
    all_dates["month_name"] = all_dates["date"].dt.strftime("%b")
    all_dates["is_fy_end"] = (all_dates["month"] == 3).astype(int)
    all_dates["is_festive_q4"] = all_dates["month"].isin([10, 11, 12]).astype(int)
    max_obs = max(obs_dates)
    all_dates["is_forecast_horizon"] = (all_dates["date"] > max_obs).astype(int)
    all_dates["date"] = all_dates["date"].dt.strftime("%Y-%m-%d")
    all_dates.to_csv(B / "dim_date.csv", index=False)

    fact_sales = panel[panel["units"] > 0][
        ["date", "state", "region", "vehicle_category", "vehicle_type", "vehicle_class", "units"]
    ].copy()
    fact_sales["date"] = pd.to_datetime(fact_sales["date"]).dt.strftime("%Y-%m-%d")
    fact_sales.to_csv(B / "fact_ev_sales.csv", index=False)

    fact_fc = fc_df.rename(columns={"forecast": "forecast_units"}).copy()
    fact_fc["date"] = pd.to_datetime(fact_fc["date"]).dt.strftime("%Y-%m-%d")
    fact_fc.to_csv(B / "fact_ev_forecast.csv", index=False)

    risk_df.to_csv(B / "fact_demand_risk.csv", index=False)
    metrics_df.to_csv(B / "fact_model_metrics.csv", index=False)
    (B / "DAX_Measures.dax").write_text(DAX_MEASURES, encoding="utf-8")
    (B / "README.md").write_text(POWERBI_README, encoding="utf-8")
    log.info("Exported Power BI star-schema bundle to %s", B)
    return B
