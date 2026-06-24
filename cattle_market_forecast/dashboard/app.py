from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cattle_market_forecast.config import load_config
from cattle_market_forecast.evaluation.backtest import run_backtest
from cattle_market_forecast.features.pipeline import build_feature_frame
from cattle_market_forecast.models.registry import get_model_registry
from cattle_market_forecast.models.trend import classify_trend


@st.cache_data(show_spinner=False)
def _load_frame(config_path: str) -> pd.DataFrame:
    config = load_config(config_path)
    return build_feature_frame(config)


@st.cache_resource(show_spinner=False)
def _load_registry(config_path: str):
    config = load_config(config_path)
    return get_model_registry(config)


def main() -> None:
    st.set_page_config(page_title="Cattle Market Forecast", layout="wide")
    st.title("Cattle Market Price & Trend Forecast")
    config_path = st.sidebar.text_input("Config path", value="config.yaml")
    config = load_config(config_path)
    frame = _load_frame(config_path)
    registry = _load_registry(config_path)
    target = st.sidebar.selectbox("Market segment", options=[column for column in config.project.get("target_series", []) if column in frame.columns])
    model_name = st.sidebar.selectbox("Model", options=list(registry.models.keys()))
    horizons = config.backtest.get("horizons", [1, 4, 12])
    feature_cols = [column for column in frame.columns if column != target]
    model = registry.models[model_name]
    model.fit(frame, target_col=target, feature_cols=feature_cols)
    output = model.predict(frame, horizons=horizons, target_col=target, feature_cols=feature_cols)
    latest_value = float(frame[target].dropna().iloc[-1])
    st.metric("Latest price", f"{latest_value:,.2f}")
    forecast_table = output.frame.copy()
    forecast_table["trend"] = forecast_table["forecast"].apply(lambda value: classify_trend((value - latest_value) / max(abs(latest_value), 1e-6), config.project.get("trend_threshold_pct", 0.02)).label)
    col1, col2 = st.columns([2, 1])
    with col1:
        fig = go.Figure()
        historical = frame[target].dropna().tail(104)
        fig.add_trace(go.Scatter(x=historical.index, y=historical.values, mode="lines", name="History"))
        fig.add_trace(go.Scatter(x=forecast_table["date"], y=forecast_table["forecast"], mode="lines+markers", name="Forecast"))
        fig.add_trace(go.Scatter(x=forecast_table["date"], y=forecast_table["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=forecast_table["date"], y=forecast_table["lower"], fill="tonexty", line=dict(width=0), name="Confidence band", opacity=0.2))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Forecasts")
        st.dataframe(forecast_table, use_container_width=True)
        if getattr(output, "feature_importance", None) is not None and not output.feature_importance.empty:
            st.subheader("Feature importance")
            st.dataframe(output.feature_importance.head(15), use_container_width=True)
    st.subheader("Backtest snapshot")
    backtest_results = run_backtest(config, registry)
    st.dataframe(backtest_results.metrics, use_container_width=True)


if __name__ == "__main__":
    main()
