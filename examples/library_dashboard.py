"""Launch Radar Quality's reusable dashboard on a local tabular dataset."""

import streamlit as st

from radar_quality import render_dashboard


st.set_page_config(
    page_title="Radar Quality",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

data_path = st.text_input(
    "Local dataset path",
    placeholder=r"D:\data\orders.csv",
    help="Supported formats: CSV, TSV, Parquet, and XLSX.",
)

if not data_path.strip():
    st.info("Enter a local dataset path to open the interactive analytics dashboard.")
    st.stop()

render_dashboard(data_path.strip(), title="Radar Analytics Studio")
