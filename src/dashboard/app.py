from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path when Streamlit runs this file directly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from src.ml.train_forecast import forecast_next_24h
from src.pipeline.config import DB_PATH, MODELS_DIR


st.set_page_config(page_title="Smart Parking Analytics", layout="wide")
st.title("Smart Parking Analytics + AI Dashboard")

con = duckdb.connect(str(DB_PATH), read_only=True)

daily = con.execute("select * from mart_daily_kpi order by event_date").fetchdf()
gender = con.execute("select * from mart_gender_kpi order by event_date, gender").fetchdf()
hourly = con.execute("select * from mart_hourly_occupancy order by ts_hour").fetchdf()
con.close()

c1, c2, c3 = st.columns(3)
c1.metric("Total Parking Events", int(daily["total_parking_events"].sum()))
c2.metric("Active Users", int(daily["total_active_users"].max()))
c3.metric("Revenue (VND)", f"{int(daily['total_revenue'].sum()):,}")

st.subheader("Daily Revenue")
fig_daily = px.line(daily, x="event_date", y="total_revenue", title="Revenue by Day")
st.plotly_chart(fig_daily, use_container_width=True)

st.subheader("Occupancy Trend")
fig_occ = px.line(hourly, x="ts_hour", y="occupancy_count", title="Hourly Occupancy")
st.plotly_chart(fig_occ, use_container_width=True)

st.subheader("Gender Distribution (Events)")
gender_agg = gender.groupby("gender", as_index=False)["events"].sum()
fig_gender = px.pie(gender_agg, names="gender", values="events")
st.plotly_chart(fig_gender, use_container_width=True)

st.subheader("AI Forecast (Next 24 Hours)")
if not (MODELS_DIR / "occupancy_forecast.joblib").exists():
    st.warning("Model chưa được train. Chạy: python -m src.main")
else:
    pred = forecast_next_24h()
    fig_pred = px.line(pred, x="ts_hour", y="forecast_occupancy", title="Forecast Occupancy")
    st.plotly_chart(fig_pred, use_container_width=True)

    risk_hours = pred[pred["anomaly_risk"] == 1]
    st.write(f"Số giờ có rủi ro bất thường: {len(risk_hours)}")
    if len(risk_hours) > 0:
        st.dataframe(risk_hours)

if (MODELS_DIR / "forecast_metadata.json").exists():
    metadata = json.loads((MODELS_DIR / "forecast_metadata.json").read_text())
    st.caption(f"Model MAE: {metadata['mae']:.2f} | Train size: {metadata['train_size']} | Test size: {metadata['test_size']}")
