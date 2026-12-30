# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..features.pipeline import make_supervised_frame, select_feature_columns
from .base import ForecastOutput

try:  # pragma: no cover
    from prophet import Prophet
except Exception:  # noqa: BLE001
    Prophet = None

try:  # pragma: no cover
    from xgboost import XGBRegressor
except Exception:  # noqa: BLE001
    XGBRegressor = None


@dataclass(slots=True)
class SeasonalNaiveForecaster:
    seasonal_period: int = 52
    name: str = "seasonal_naive"
    history_: pd.Series | None = field(default=None, init=False)

    def fit(self, frame: pd.DataFrame, target_col: str, feature_cols: list[str] | None = None) -> "SeasonalNaiveForecaster":
        self.history_ = frame[target_col].dropna().astype(float).copy()
        return self

    def predict(self, frame: pd.DataFrame, horizons: list[int], target_col: str, feature_cols: list[str] | None = None) -> ForecastOutput:
        history = self.history_ if self.history_ is not None else frame[target_col].dropna().astype(float)
        if history.empty:
            raise ValueError("Seasonal naive forecaster requires non-empty history")
        recent = history.iloc[-self.seasonal_period :]
        if len(recent) < max(horizons):
            recent = history.iloc[-1:]
        last_index = frame.index[-1]
        rows = []
        for horizon in horizons:
            if len(history) >= self.seasonal_period and horizon <= self.seasonal_period:
                value = float(history.iloc[-self.seasonal_period])
            else:
                value = float(history.iloc[-1])
            lower = value * 0.97
            upper = value * 1.03
            rows.append({"date": last_index + pd.Timedelta(weeks=horizon), "horizon": horizon, "forecast": value, "lower": lower, "upper": upper})
        forecast_frame = pd.DataFrame(rows)
        return ForecastOutput(model_name=self.name, target_col=target_col, frame=forecast_frame)


@dataclass(slots=True)
class SarimaxForecaster:
    order: tuple[int, int, int] = (1, 1, 1)
    seasonal_order: tuple[int, int, int, int] = (1, 0, 1, 52)
    name: str = "sarimax"
    model_: Any = field(default=None, init=False)
    result_: Any = field(default=None, init=False)

    def fit(self, frame: pd.DataFrame, target_col: str, feature_cols: list[str] | None = None) -> "SarimaxForecaster":
        series = frame[target_col].dropna().astype(float)
        self.model_ = SARIMAX(series, order=self.order, seasonal_order=self.seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
        self.result_ = self.model_.fit(disp=False)
        return self

    def predict(self, frame: pd.DataFrame, horizons: list[int], target_col: str, feature_cols: list[str] | None = None) -> ForecastOutput:
        if self.result_ is None:
            raise ValueError("SARIMAX model must be fit before predict")
        max_horizon = max(horizons)
        forecast = self.result_.get_forecast(steps=max_horizon)
        mean = forecast.predicted_mean
        conf = forecast.conf_int(alpha=0.2)
        rows = []
        last_index = frame.index[-1]
        for horizon in horizons:
            rows.append(
                {
                    "date": last_index + pd.Timedelta(weeks=horizon),
                    "horizon": horizon,
                    "forecast": float(mean.iloc[horizon - 1]),
                    "lower": float(conf.iloc[horizon - 1, 0]),
                    "upper": float(conf.iloc[horizon - 1, 1]),
                }
            )
        return ForecastOutput(model_name=self.name, target_col=target_col, frame=pd.DataFrame(rows))


@dataclass(slots=True)
class ProphetForecaster:
    name: str = "prophet"
    model_: Any = field(default=None, init=False)
    fallback_: SeasonalNaiveForecaster = field(default_factory=SeasonalNaiveForecaster, init=False)

    def fit(self, frame: pd.DataFrame, target_col: str, feature_cols: list[str] | None = None) -> "ProphetForecaster":
        self.fallback_.fit(frame, target_col, feature_cols)
        if Prophet is None:
            return self
        prophet_frame = frame[[target_col]].dropna().reset_index().rename(columns={"date": "ds", target_col: "y"})
        self.model_ = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        self.model_.fit(prophet_frame)
        return self

    def predict(self, frame: pd.DataFrame, horizons: list[int], target_col: str, feature_cols: list[str] | None = None) -> ForecastOutput:
        if self.model_ is None or Prophet is None:
            return self.fallback_.predict(frame, horizons, target_col, feature_cols)
        periods = max(horizons)
        future = self.model_.make_future_dataframe(periods=periods, freq="W")
        forecast = self.model_.predict(future)
        rows = []
        last_index = frame.index[-1]
        for horizon in horizons:
            row = forecast.iloc[-periods + horizon - 1]
            rows.append(
                {
                    "date": last_index + pd.Timedelta(weeks=horizon),
                    "horizon": horizon,
                    "forecast": float(row["yhat"]),
                    "lower": float(row["yhat_lower"]),
                    "upper": float(row["yhat_upper"]),
                }
            )
        return ForecastOutput(model_name=self.name, target_col=target_col, frame=pd.DataFrame(rows))


@dataclass(slots=True)
class GradientBoostingForecaster:
    n_estimators: int = 500
    max_depth: int = 6
    learning_rate: float = 0.03
    name: str = "xgboost"
    models_: dict[int, Any] = field(default_factory=dict, init=False)
    residual_std_: dict[int, float] = field(default_factory=dict, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)
    feature_importance_: pd.DataFrame | None = field(default=None, init=False)

    def _make_estimator(self) -> Any:
        if XGBRegressor is not None:
            return XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=0.9,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                objective="reg:squarederror",
                random_state=42,
            )
        return HistGradientBoostingRegressor(max_depth=self.max_depth, learning_rate=self.learning_rate)

    def fit(self, frame: pd.DataFrame, target_col: str, feature_cols: list[str] | None = None) -> "GradientBoostingForecaster":
        features = feature_cols or select_feature_columns(frame, target_col)
        self.feature_names_ = [column for column in features if column in frame.columns]
        self.models_.clear()
        self.residual_std_.clear()
        importances: list[pd.DataFrame] = []
        for horizon in [1, 4, 12]:
            supervised = make_supervised_frame(frame[self.feature_names_ + [target_col]].copy(), target_col=target_col, feature_cols=self.feature_names_, horizons=[horizon])
            supervised = supervised.dropna(subset=self.feature_names_ + [f"target_{horizon}"])
            x = supervised[self.feature_names_]
            y = supervised[f"target_{horizon}"]
            model = self._make_estimator()
            if isinstance(model, XGBRegressor):
                model.fit(x, y)
                importances.append(pd.DataFrame({"feature": self.feature_names_, "importance": model.feature_importances_}))
            else:
                model = MultiOutputRegressor(model)
                model.fit(x, y.to_frame())
            predictions = model.predict(x)
            residuals = y.to_numpy() - np.asarray(predictions).reshape(-1)
            self.models_[horizon] = model
            self.residual_std_[horizon] = float(np.std(residuals) if len(residuals) else 1.0)
        if importances:
            combined = pd.concat(importances, ignore_index=True)
            self.feature_importance_ = combined.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False)
        return self

    def predict(self, frame: pd.DataFrame, horizons: list[int], target_col: str, feature_cols: list[str] | None = None) -> ForecastOutput:
        if not self.models_:
            raise ValueError("Gradient boosting model must be fit before predict")
        features = self.feature_names_ or (feature_cols or select_feature_columns(frame, target_col))
        last_row = frame.iloc[-1:][features]
        rows = []
        last_index = frame.index[-1]
        for horizon in horizons:
            model = self.models_.get(horizon) or self.models_.get(1)
            if model is None:
                raise ValueError(f"No model trained for horizon {horizon}")
            prediction = float(np.asarray(model.predict(last_row)).reshape(-1)[0])
            std = self.residual_std_.get(horizon, 1.0)
            rows.append(
                {
                    "date": last_index + pd.Timedelta(weeks=horizon),
                    "horizon": horizon,
                    "forecast": prediction,
                    "lower": prediction - 1.96 * std,
                    "upper": prediction + 1.96 * std,
                }
            )
        return ForecastOutput(model_name=self.name, target_col=target_col, frame=pd.DataFrame(rows), feature_importance=self.feature_importance_)
