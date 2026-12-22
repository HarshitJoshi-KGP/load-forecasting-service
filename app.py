"""Dashboard. Run from the project root: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.anomaly_detection import WEEK, inject_anomalies
from src.data import load_data
from src.service import ModelStore

RESULTS = Path(__file__).parent / "results"
NAMES = {"XGBoost": "xgboost", "Prophet": "prophet", "SARIMA": "arima", "Same as last week": "seasonal_naive"}

st.set_page_config(page_title="Load Forecasting", layout="wide")
st.title("Electricity load: forecasts and anomalies")
st.caption("PJM East hourly load, 2002 to 2018")

store = st.cache_resource(ModelStore)()
y = st.cache_data(load_data)()
tab_forecast, tab_anomaly, tab_accuracy = st.tabs(["Forecast", "Anomalies", "Accuracy"])


def line(x, values, name, **kw):
    return go.Scatter(x=x, y=values, name=name, mode="lines", **kw)


with tab_forecast:
    left, right = st.columns(2)
    choice = left.selectbox("Model", list(NAMES))
    horizon = right.slider("Hours ahead", 24, 720, 168, step=24)
    with st.spinner(f"Fitting {choice} (first use only)"):
        pred = store.get(NAMES[choice]).predict(horizon)
    recent = y.iloc[-24 * 14:]
    fig = go.Figure([
        line(recent.index, recent, "Actual", line_color="#4c78a8"),
        line(pred.index, pred["yhat_upper"], "Upper", line_width=0, showlegend=False),
        line(pred.index, pred["yhat_lower"], "90% interval", line_width=0, fill="tonexty",
             fillcolor="rgba(245,133,24,0.2)"),
        line(pred.index, pred["yhat"], "Forecast", line_color="#f58518"),
    ])
    fig.update_layout(yaxis_title="Load (MW)", height=480, hovermode="x unified")
    st.plotly_chart(fig, key="forecast_chart")
    if horizon > WEEK:
        st.info("Accuracy was only tested up to 7 days ahead.")

with tab_anomaly:
    left, right = st.columns(2)
    weeks = left.slider("Weeks to check", 2, 26, 8)
    faults = right.toggle("Add test faults", value=True, help="Injects known faults so you can see what is caught")
    series, label = y.iloc[-WEEK * (weeks + 1):], None
    if faults:
        series, label, _ = inject_anomalies(series, events_per_type=max(1, weeks // 4), seed=weeks)
    with st.spinner("Fitting the detector (first use only)"):
        found = store.get("detector").detect(series)
    hits = found[found["is_anomaly"]]
    fig = go.Figure([line(found.index, found["load_MW"], "Load", line_color="#4c78a8")])
    if label is not None:
        fig.add_trace(line(found.index, found["load_MW"].where(label.loc[found.index]), "Injected fault",
                           line=dict(color="#54a24b", width=6), opacity=0.5))
    fig.add_trace(go.Scatter(x=hits.index, y=hits["load_MW"], name="Flagged", mode="markers",
                             marker=dict(color="#e45756", size=7)))
    fig.update_layout(yaxis_title="Load (MW)", height=480)
    st.plotly_chart(fig, key="anomaly_chart")
    st.write(f"{len(hits)} of {len(found)} hours flagged.")
    st.dataframe(hits[["load_MW", "anomaly_score"]].round(1).sort_values("anomaly_score", ascending=False))

with tab_accuracy:
    for name, title in [("backtest.csv", "Forecasting: 24 test weeks, one a month over two years"),
                        ("anomaly_detection.csv", "Anomaly detection: injected faults in a held-out year")]:
        st.subheader(title)
        path = RESULTS / name
        if path.exists():
            st.dataframe(pd.read_csv(path, index_col=0))
        else:
            st.warning(f"{name} not found: run the scripts in scripts/ first.")
