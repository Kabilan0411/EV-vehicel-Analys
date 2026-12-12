"""Data Setup & Pipeline Execution page."""
from __future__ import annotations

import subprocess
import sys

import pandas as pd
import streamlit as st

from dashboard import common as C
from src.config import PROJECT_ROOT, REQUIRED_FILES, get_paths
from src.data_loader import SchemaError, UPLOAD_HELP, save_uploaded_csv, validate_dataset


def render() -> None:
    C.hero_header(
        "Data Setup & Pipeline Runner",
        "Validate EV_Dataset.csv, trigger full ML/SQL/Excel/Power BI execution, and inspect artifact readiness.",
        badge="PIPELINE CONTROL",
        icon_name="settings",
        image_file="ev_charging.webp",
    )
    paths = get_paths()
    st.markdown(UPLOAD_HELP)
    st.caption(f"Raw data folder: `{paths.raw}`")

    rep = validate_dataset(paths.raw)
    rows = [
        {"file": v["filename"], "found": v["exists"], "size_mb": v.get("size_mb"),
         "problems": "; ".join(v["problems"]) or "OK"}
        for v in rep["files"].values()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if rep["valid"]:
        st.success("`EV_Dataset.csv` is present and passes schema validation.")

    C.section_header("Upload or Replace EV Dataset", icon_name="upload")
    up = st.file_uploader(REQUIRED_FILES["ev_sales"], type="csv", key="up_ev")
    if up is not None and st.button("Save EV_Dataset.csv", key="save_ev"):
        try:
            save_uploaded_csv(up, paths.raw)
            st.success("Saved EV_Dataset.csv. Reload the page to refresh.")
        except SchemaError as exc:
            st.error(str(exc))

    C.section_header("Run End-to-End Pipeline", icon_name="cpu", color="#FFD700")
    c1, c2, c3 = st.columns(3)
    n_series = c1.slider("Max active series", 50, 1000, 500, step=50, key="su_n")
    skip_ml = c2.checkbox("Skip ML (EDA + Stats only)", value=False, key="su_skip")
    fast = c3.checkbox("Fast mode", value=False, key="su_fast")
    if st.button("Run Pipeline", type="primary", disabled=not rep["valid"], key="su_run"):
        cmd = [sys.executable, str(PROJECT_ROOT / "run_pipeline.py"), "--home", str(paths.home), "--n-series", str(n_series)]
        cmd += (["--skip-ml"] if skip_ml else []) + (["--fast"] if fast else [])
        with st.spinner("Running EV analytics, statistics, ML models, SQL, Excel & Power BI exports..."):
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
        st.cache_data.clear()
        (st.success if res.returncode == 0 else st.error)("Pipeline finished." if res.returncode == 0 else "Pipeline failed.")
        st.code((res.stdout + res.stderr)[-4000:])

    C.section_header("Artifact, Export & Database Status", icon_name="database", color="#00A86B")
    st.dataframe(
        pd.DataFrame([{"artifact": k, "available": v} for k, v in C.artifacts_status().items()]),
        hide_index=True,
        width="stretch",
    )
