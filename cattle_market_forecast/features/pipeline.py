from __future__ import annotations

from typing import Iterable

import pandas as pd

from ..config import ProjectConfig
from ..data_ingestion.scheduler import load_market_frame
from .engineering import add_lag_features, add_spread_features, add_time_features

TARGET_COLUMNS = ["feeder_cattle", "fed_cattle", "regional_cash"]


def build_feature_frame(config: ProjectConfig, market_frame: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = market_frame.copy() if market_frame is not None else load_market_frame(config).copy()
    frame = frame.sort_index()
    frame = add_time_features(frame)
    frame = add_spread_features(frame)
    frame = add_lag_features(frame, columns=[column for column in TARGET_COLUMNS if column in frame.columns], lags=[1, 4, 12, 52])
    if "drought_index" in frame.columns:
        frame["drought_pressure"] = frame["drought_index"].rolling(4, min_periods=1).mean()
    if "corn" in frame.columns:
        frame["corn_yoy"] = frame["corn"].pct_change(52)
    if "rates" in frame.columns:
        frame["rates_change_4w"] = frame["rates"].diff(4)
    return frame.dropna(how="all")


def make_supervised_frame(frame: pd.DataFrame, target_col: str, feature_cols: Iterable[str] | None, horizons: list[int]) -> pd.DataFrame:
    supervised = frame.copy()
    features = list(feature_cols) if feature_cols is not None else [column for column in supervised.columns if column != target_col]
    for horizon in horizons:
        supervised[f"target_{horizon}"] = supervised[target_col].shift(-horizon)
    supervised = supervised.dropna(subset=features)
    return supervised


def select_feature_columns(frame: pd.DataFrame, target_col: str) -> list[str]:
    excluded = {target_col}
    excluded.update({f"target_{horizon}" for horizon in range(1, 49)})
    return [column for column in frame.columns if column not in excluded]
