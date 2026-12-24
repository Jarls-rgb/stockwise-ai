from __future__ import annotations

import json
import streamlit as st

from stockwise.config import ARTIFACTS_DIR
from stockwise.train import train_and_evaluate

st.set_page_config(page_title="StockWise AI", layout="wide")
st.title("StockWise AI — Demand Forecasting & Inventory Simulation")
st.caption("Historical sales act as demand proxy; inventory metrics use clearly labeled simulated assumptions.")

metrics_path = ARTIFACTS_DIR / "metrics.json"
if st.button("Run / Refresh Training") or not metrics_path.exists():
    report = train_and_evaluate()
else:
    report = json.loads(metrics_path.read_text(encoding="utf-8"))

st.subheader(f"Active Model: {report['model_name']}")
c1, c2 = st.columns(2)
c1.json(report["baseline_metrics"])
c2.json(report["model_metrics"])
st.subheader("Simulated Inventory Metrics")
st.json(report["simulated_inventory"])
