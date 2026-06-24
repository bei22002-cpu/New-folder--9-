from __future__ import annotations

import pandas as pd


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    engineered = frame.copy()
    engineered["weekofyear"] = engineered.index.isocalendar().week.astype(int)
    engineered["month"] = engineered.index.month
    engineered["quarter"] = engineered.index.quarter
    engineered["year"] = engineered.index.year
    engineered["season_sin"] = pd.Series(
        (engineered.index.dayofyear / 365.25).apply(lambda value: __import__("math").sin(2 * __import__("math").pi * value)),
        index=engineered.index,
    )
    engineered["season_cos"] = pd.Series(
        (engineered.index.dayofyear / 365.25).apply(lambda value: __import__("math").cos(2 * __import__("math").pi * value)),
        index=engineered.index,
    )
    return engineered


def add_lag_features(frame: pd.DataFrame, columns: list[str], lags: list[int]) -> pd.DataFrame:
    engineered = frame.copy()
    for column in columns:
        for lag in lags:
            engineered[f"{column}_lag_{lag}"] = engineered[column].shift(lag)
            engineered[f"{column}_roll_{lag}"] = engineered[column].rolling(lag, min_periods=1).mean()
            engineered[f"{column}_diff_{lag}"] = engineered[column].diff(lag)
    return engineered


def add_spread_features(frame: pd.DataFrame) -> pd.DataFrame:
    engineered = frame.copy()
    if {"feeder_cattle", "fed_cattle"}.issubset(engineered.columns):
        engineered["feeder_fed_spread"] = engineered["feeder_cattle"] - engineered["fed_cattle"]
    if {"live_cattle_futures", "regional_cash"}.issubset(engineered.columns):
        engineered["basis_cash"] = engineered["live_cattle_futures"] - engineered["regional_cash"]
    if {"feeder_cattle", "corn"}.issubset(engineered.columns):
        engineered["feed_cost_proxy"] = engineered["feeder_cattle"] / engineered["corn"].replace(0, pd.NA)
    return engineered
