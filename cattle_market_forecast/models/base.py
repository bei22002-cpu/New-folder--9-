# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd


@dataclass(slots=True)
class ForecastOutput:
    model_name: str
    target_col: str
    frame: pd.DataFrame
    feature_importance: pd.DataFrame | None = None
    metadata: dict[str, str] = field(default_factory=dict)


class ForecastModel(Protocol):
    name: str

    def fit(self, frame: pd.DataFrame, target_col: str, feature_cols: list[str] | None = None) -> "ForecastModel":
        raise NotImplementedError

    def predict(self, frame: pd.DataFrame, horizons: list[int], target_col: str, feature_cols: list[str] | None = None) -> ForecastOutput:
        raise NotImplementedError
