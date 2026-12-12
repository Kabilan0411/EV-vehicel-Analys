"""Shared UI helpers, Lucide SVG loader, image assets, and Rosso Performance theme."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, get_paths

CORE_ARTIFACTS = [
    "ev_panel_clean.parquet",
    "monthly_totals.parquet",
    "agg_state_month.parquet",
    "agg_series.parquet",
    "agg_state.parquet",
    "agg_category_year.parquet",
    "monthly_seasonality.parquet",
    "stats_summary.json",
]
MODEL_ARTIFACTS = [
    "forecasts.parquet",
    "series_monthly.parquet",
    "demand_risk.parquet",
    "model_metrics.csv",
    "test_predictions.parquet",
]

ICONS_DIR = PROJECT_ROOT / "assets" / "icons"
IMAGES_DIR = PROJECT_ROOT / "assets" / "images"

ACCENTS = {
    "red": ("#FF2800", "#780000", "rgba(255, 40, 0, 0.20)"),
    "racing": ("#D40000", "#780000", "rgba(212, 0, 0, 0.20)"),
    "yellow": ("#FFD700", "#9E7B00", "rgba(255, 215, 0, 0.16)"),
    "blue": ("#007BFF", "#004699", "rgba(0, 123, 255, 0.18)"),
    "green": ("#00A86B", "#005E3B", "rgba(0, 168, 107, 0.18)"),
    "silver": ("#C0C0C0", "#555862", "rgba(192, 192, 192, 0.14)"),
}

NAV_ICONS = [
    "layout-dashboard",
    "map-pin",
    "car",
    "bar-chart-3",
    "trending-up",
    "shield-alert",
    "cpu",
    "sparkles",
    "database",
    "settings",
]


@lru_cache(maxsize=64)
def icon_svg(name: str, size: int = 18, color: str = "currentColor", stroke_width: float = 1.8) -> str:
    """Return an official Lucide SVG icon from ``assets/icons/`` with consistent sizing."""
    path = ICONS_DIR / f"{name}.svg"
    if not path.is_file():
        return ""
    svg = path.read_text(encoding="utf-8")
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.DOTALL).strip()
    svg = re.sub(r'width="[^"]+"', f'width="{size}"', svg)
    svg = re.sub(r'height="[^"]+"', f'height="{size}"', svg)
    svg = re.sub(r'stroke="[^"]+"', f'stroke="{color}"', svg)
    svg = re.sub(r'stroke-width="[^"]+"', f'stroke-width="{stroke_width}"', svg)
    svg = svg.replace("<svg ", '<svg style="vertical-align:-0.18em;flex-shrink:0;" ', 1)
    return svg


def _nav_icon_css() -> str:
    """Inject official Lucide SVG icons into sidebar radio items without altering radio options."""
    rules = []
    for idx, name in enumerate(NAV_ICONS, start=1):
        path = ICONS_DIR / f"{name}.svg"
        if not path.is_file():
            continue
        svg = path.read_text(encoding="utf-8")
        svg = re.sub(r"<!--.*?-->", "", svg, flags=re.DOTALL).strip()
        svg = re.sub(r'width="[^"]+"', 'width="16"', svg)
        svg = re.sub(r'height="[^"]+"', 'height="16"', svg)
        svg = re.sub(r'stroke="[^"]+"', 'stroke="#C0C0C0"', svg)
        svg = re.sub(r'stroke-width="[^"]+"', 'stroke-width="1.9"', svg)
        encoded = svg.replace("#", "%23").replace('"', "'").replace("\n", " ")
        rules.append(
            f'[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type({idx}) > div:last-child::before {{'
            f'content: ""; display: inline-block; width: 16px; height: 16px; margin-right: 10px; '
            f'vertical-align: -3px; background-image: url("data:image/svg+xml;utf8,{encoded}"); '
            f'background-size: contain; background-repeat: no-repeat; }}'
        )
    return "\n".join(rules)


BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F8F9FA;
}
h1, h2, h3, .hero-title, .kpi .v, .brand-title {
    font-family: 'Space Grotesk', 'Manrope', sans-serif;
}

.stApp {
    background-color: #101014;
    background-image:
        radial-gradient(ellipse 85% 45% at 15% 0%, rgba(255, 40, 0, 0.14) 0%, rgba(16, 16, 20, 0) 65%),
        radial-gradient(ellipse 70% 40% at 92% 8%, rgba(120, 0, 0, 0.22) 0%, rgba(16, 16, 20, 0) 60%),
        linear-gradient(180deg, rgba(16, 16, 20, 0.94) 0%, rgba(16, 16, 20, 0.98) 100%),
        url("app/static/images/texture_carbon.webp");
    background-size: auto, auto, auto, 420px;
    background-attachment: fixed;
}

.block-container {
    padding-top: 1.35rem;
    padding-bottom: 2.5rem;
    max-width: 1460px;
}

/* Collapsible Sidebar - Carbon & Metallic Trim */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101014 0%, #15151B 55%, #101014 100%);
    border-right: 1px solid rgba(192, 192, 192, 0.16);
}
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 5px;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: rgba(28, 28, 34, 0.55);
    border: 1px solid rgba(192, 192, 192, 0.10);
    border-radius: 10px;
    padding: 9px 12px;
    transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: linear-gradient(90deg, rgba(255, 40, 0, 0.16), rgba(28, 28, 34, 0.85));
    border-color: rgba(255, 40, 0, 0.55);
    transform: translateX(2px);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, rgba(255, 40, 0, 0.26) 0%, rgba(120, 0, 0, 0.28) 100%);
    border-color: #FF2800;
    box-shadow: inset 3px 0 0 #FF2800, 0 4px 14px rgba(255, 40, 0, 0.15);
}

/* Brand Plate */
.brand-box {
    position: relative;
    overflow: hidden;
    background:
        linear-gradient(135deg, rgba(255, 40, 0, 0.24) 0%, rgba(28, 28, 34, 0.94) 65%),
        url("app/static/images/texture_metal.webp");
    background-size: cover;
    border: 1px solid rgba(192, 192, 192, 0.28);
    border-left: 4px solid #FF2800;
    border-radius: 14px;
    padding: 15px 16px;
    margin-bottom: 14px;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.45);
}
.brand-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #F8F9FA;
}
.brand-sub {
    font-family: 'Manrope', sans-serif;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #C0C0C0;
    margin-top: 4px;
}

/* Luxury Automotive Hero Banner */
.rosso-hero {
    position: relative;
    overflow: hidden;
    border-radius: 18px;
    border: 1px solid rgba(192, 192, 192, 0.24);
    background: #1C1C22;
    min-height: 184px;
    display: flex;
    align-items: center;
    margin-bottom: 20px;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.55);
}
.rosso-hero.compact {
    min-height: 132px;
}
.rosso-hero-bg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center 55%;
    filter: saturate(1.12) contrast(1.06);
    z-index: 0;
}
.rosso-hero-overlay {
    position: absolute;
    inset: 0;
    background: linear-gradient(
        100deg,
        rgba(16, 16, 20, 0.96) 0%,
        rgba(16, 16, 20, 0.88) 44%,
        rgba(120, 0, 0, 0.68) 76%,
        rgba(255, 40, 0, 0.38) 100%
    );
    z-index: 1;
}
.rosso-hero-content {
    position: relative;
    z-index: 2;
    padding: 24px 28px;
    max-width: 780px;
}
.rosso-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-family: 'Manrope', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #FFD700;
    background: rgba(16, 16, 20, 0.78);
    border: 1px solid rgba(255, 215, 0, 0.45);
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 10px;
}
.rosso-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    line-height: 1.15;
    color: #F8F9FA;
    margin: 0;
}
.rosso-hero-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.94rem;
    color: #D5D8DC;
    margin-top: 8px;
    line-height: 1.48;
}

/* Premium Gradient KPI Cards */
.kpi-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(145deg, rgba(28, 28, 34, 0.94) 0%, rgba(16, 16, 20, 0.92) 100%);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(192, 192, 192, 0.20);
    border-radius: 15px;
    padding: 16px 18px;
    margin-bottom: 12px;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.40);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}
.kpi-card:hover {
    transform: translateY(-3px);
    border-color: rgba(255, 40, 0, 0.65);
    box-shadow: 0 14px 32px rgba(255, 40, 0, 0.14);
}
.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
}
.kpi-label {
    font-family: 'Manrope', sans-serif;
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #C0C0C0;
}
.kpi-icon-pill {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.18;
    color: #F8F9FA;
    margin-bottom: 6px;
}
.kpi-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.80rem;
    color: #C0C0C0;
}

/* Bento Vehicle Cards */
.bento-card {
    position: relative;
    overflow: hidden;
    border-radius: 16px;
    border: 1px solid rgba(192, 192, 192, 0.22);
    background: #1C1C22;
    min-height: 185px;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.45);
    transition: transform 0.24s ease, border-color 0.24s ease;
}
.bento-card:hover {
    transform: translateY(-3px);
    border-color: #FF2800;
}
.bento-img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    z-index: 0;
}
.bento-overlay {
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, rgba(16, 16, 20, 0.18) 0%, rgba(16, 16, 20, 0.72) 55%, rgba(16, 16, 20, 0.95) 100%);
    z-index: 1;
}
.bento-body {
    position: relative;
    z-index: 2;
    padding: 16px 18px;
}
.bento-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'Manrope', sans-serif;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #F8F9FA;
    background: rgba(255, 40, 0, 0.86);
    padding: 3px 9px;
    border-radius: 6px;
    margin-bottom: 6px;
}
.bento-metric {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8F9FA;
}
.bento-caption {
    font-size: 0.78rem;
    color: #C0C0C0;
}

/* Section Headers, Notes & Status Pills */
.sec-head {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 14px 0 8px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid rgba(192, 192, 192, 0.16);
}
.sec-head-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: #F8F9FA;
}
.sec-head-sub {
    font-size: 0.82rem;
    color: #C0C0C0;
    margin-left: auto;
}

.note {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    background: linear-gradient(90deg, rgba(255, 40, 0, 0.12), rgba(28, 28, 34, 0.88));
    border: 1px solid rgba(192, 192, 192, 0.22);
    border-left: 4px solid #FF2800;
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 0.90rem;
    color: #F8F9FA;
    margin-bottom: 14px;
}

.status-pill {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(28, 28, 34, 0.88);
    border: 1px solid rgba(192, 192, 192, 0.18);
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 0.80rem;
    margin-bottom: 7px;
    color: #F8F9FA;
}

/* Buttons, Tabs, Inputs, Tables */
.stDownloadButton > button, .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #FF2800 0%, #D40000 100%) !important;
    color: #F8F9FA !important;
    border: 1px solid rgba(255, 215, 0, 0.35) !important;
    border-radius: 10px !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 700 !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover, .stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 20px rgba(255, 40, 0, 0.35) !important;
    transform: translateY(-1px);
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid rgba(192, 192, 192, 0.16);
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Manrope', sans-serif;
    font-weight: 600;
    border-radius: 10px 10px 0 0;
    padding: 8px 16px;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(28, 28, 34, 0.72);
    border: 1px solid rgba(192, 192, 192, 0.18) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(8px);
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(192, 192, 192, 0.20);
    border-radius: 12px;
    overflow: hidden;
}
</style>
"""


def inject_css() -> None:
    st.markdown(BASE_CSS + f"<style>{_nav_icon_css()}</style>", unsafe_allow_html=True)


def hero_header(
    title: str,
    subtitle: str,
    badge: str = "ROSSO PERFORMANCE INTELLIGENCE",
    icon_name: str = "gauge",
    image_file: str = "hero_red_ev.webp",
    compact: bool = True,
) -> None:
    """Render automotive hero banner with real photograph & Ferrari Red gradient overlay."""
    cls = "rosso-hero compact" if compact else "rosso-hero"
    ic = icon_svg(icon_name, size=14, color="#FFD700")
    st.markdown(
        f'<div class="{cls}">'
        f'<img class="rosso-hero-bg" src="app/static/images/{image_file}" loading="lazy" alt="{title}"/>'
        f'<div class="rosso-hero-overlay"></div>'
        f'<div class="rosso-hero-content">'
        f'<div class="rosso-badge">{ic}<span>{badge}</span></div>'
        f'<h1 class="rosso-hero-title">{title}</h1>'
        f'<div class="rosso-hero-sub">{subtitle}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, icon_name: str = "activity", subtitle: str = "", color: str = "#FF2800") -> None:
    ic = icon_svg(icon_name, size=19, color=color)
    sub_html = f'<span class="sec-head-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f'<div class="sec-head">{ic}<span class="sec-head-title">{title}</span>{sub_html}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _read_parquet(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def processed_path(name: str) -> Path:
    return get_paths().processed / name


def load(name: str) -> pd.DataFrame | None:
    p = processed_path(name)
    if not p.is_file():
        return None
    return _read_parquet(str(p), p.stat().st_mtime) if p.suffix == ".parquet" else _read_csv(str(p), p.stat().st_mtime)


def load_json(name: str) -> dict | None:
    p = processed_path(name)
    return json.loads(p.read_text()) if p.is_file() else None


def artifacts_status() -> dict[str, bool]:
    paths = get_paths()
    status = {n: processed_path(n).is_file() for n in CORE_ARTIFACTS + MODEL_ARTIFACTS}
    status["EV_Demand_Analytics_Report.xlsx"] = (paths.reports / "EV_Demand_Analytics_Report.xlsx").is_file()
    status["powerbi/fact_ev_sales.csv"] = (paths.powerbi / "fact_ev_sales.csv").is_file()
    status["database/ev_demandsense.db"] = (paths.database / "ev_demandsense.db").is_file()
    return status


def core_ready() -> bool:
    return all(processed_path(n).is_file() for n in CORE_ARTIFACTS)


def model_ready() -> bool:
    return all(processed_path(n).is_file() for n in MODEL_ARTIFACTS)


def missing_notice(what: str = "analysis") -> None:
    st.warning(
        f"The {what} results are not available yet. Open **Data Setup** in the sidebar, ensure "
        "`EV_Dataset.csv` is in `data/raw/` (or upload it), and run the pipeline."
    )


def fmt_int(x: float) -> str:
    return f"{x:,.0f}"


def kpi_row(items: list[tuple]) -> None:
    """Render premium gradient KPI cards.

    Each item is ``(label, value, sub)`` or ``(label, value, sub, icon_name, accent)``.
    """
    cols = st.columns(len(items))
    default_accents = ["red", "yellow", "blue", "green"]
    default_icons = ["zap", "map-pin", "car", "cpu"]
    for idx, (col, item) in enumerate(zip(cols, items)):
        label, value, sub = item[0], item[1], item[2]
        ic_name = item[3] if len(item) > 3 else default_icons[idx % len(default_icons)]
        acc_key = item[4] if len(item) > 4 else default_accents[idx % len(default_accents)]
        c1, c2, glow = ACCENTS.get(acc_key, ACCENTS["red"])
        ic = icon_svg(ic_name, size=17, color="#F8F9FA")
        col.markdown(
            f'<div class="kpi-card" style="border-top:3px solid {c1};">'
            f'<div class="kpi-top"><span class="kpi-label">{label}</span>'
            f'<span class="kpi-icon-pill" style="background:linear-gradient(135deg,{c1},{c2});'
            f'box-shadow:0 4px 12px {glow};">{ic}</span></div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{sub}</div></div>',
            unsafe_allow_html=True,
        )


def bento_vehicle_card(col, image_file: str, tag: str, metric: str, caption: str, icon_name: str = "car") -> None:
    ic = icon_svg(icon_name, size=13, color="#F8F9FA")
    col.markdown(
        f'<div class="bento-card">'
        f'<img class="bento-img" src="app/static/images/{image_file}" loading="lazy" alt="{tag}"/>'
        f'<div class="bento-overlay"></div>'
        f'<div class="bento-body">'
        f'<div class="bento-tag">{ic}<span>{tag}</span></div>'
        f'<div class="bento-metric">{metric}</div>'
        f'<div class="bento-caption">{caption}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def csv_download(df: pd.DataFrame, label: str, filename: str, key: str) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv", key=key)


def note(text: str, icon_name: str = "sparkles") -> None:
    ic = icon_svg(icon_name, size=18, color="#FF2800")
    st.markdown(f'<div class="note">{ic}<div>{text}</div></div>', unsafe_allow_html=True)


def multiselect_filter(label: str, series: pd.Series, key: str) -> list[str]:
    options = sorted(series.astype(str).unique())
    return st.multiselect(label, options, default=[], key=key, placeholder="All")


def apply_filter(df: pd.DataFrame, col: str, selected: list[str]) -> pd.DataFrame:
    return df[df[col].astype(str).isin(selected)] if selected else df
