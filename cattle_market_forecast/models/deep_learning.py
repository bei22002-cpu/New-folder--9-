# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..features.pipeline import select_feature_columns
from .baselines import SeasonalNaiveForecaster
from .base import ForecastOutput

try:  # pragma: no cover
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except Exception:  # noqa: BLE001
    torch = None
    nn = None
    DataLoader = None
    Dataset = object


class _WindowDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, window_size: int) -> None:
        self.features = features
        self.targets = targets
        self.window_size = window_size

    def __len__(self) -> int:
        return max(0, len(self.features) - self.window_size)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        start = index
        end = index + self.window_size
        return self.features[start:end], self.targets[end - 1]


class _GRUNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float, horizon_count: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, horizon_count))

    def forward(self, inputs: Any) -> Any:
        outputs, _ = self.gru(inputs)
        return self.head(outputs[:, -1, :])


@dataclass(slots=True)
class GRUForecaster:
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    batch_size: int = 32
    epochs: int = 20
    window_size: int = 16
    name: str = "gru"
    model_: Any = field(default=None, init=False)
    scaler_mean_: np.ndarray | None = field(default=None, init=False)
    scaler_std_: np.ndarray | None = field(default=None, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)
    fallback_: SeasonalNaiveForecaster = field(default_factory=SeasonalNaiveForecaster, init=False)
    residual_std_: dict[int, float] = field(default_factory=dict, init=False)

    def _normalize(self, values: np.ndarray) -> np.ndarray:
        if self.scaler_mean_ is None or self.scaler_std_ is None:
            return values
        return (values - self.scaler_mean_) / self.scaler_std_

    def _denormalize(self, values: np.ndarray) -> np.ndarray:
        if self.scaler_mean_ is None or self.scaler_std_ is None:
            return values
        return values * self.scaler_std_[0] + self.scaler_mean_[0]

    def fit(self, frame: pd.DataFrame, target_col: str, feature_cols: list[str] | None = None) -> "GRUForecaster":
        self.fallback_.fit(frame, target_col, feature_cols)
        features = feature_cols or select_feature_columns(frame, target_col)
        self.feature_names_ = [column for column in features if column in frame.columns]
        if torch is None:
            return self
        train = frame[self.feature_names_ + [target_col]].dropna().copy()
        values = train.to_numpy(dtype=np.float32)
        self.scaler_mean_ = values.mean(axis=0)
        self.scaler_std_ = values.std(axis=0) + 1e-6
        normalized = self._normalize(values)
        horizons = [1, 4, 12]
        targets = np.column_stack([train[target_col].shift(-horizon).to_numpy(dtype=np.float32) for horizon in horizons])
        valid = ~np.isnan(targets).any(axis=1)
        normalized = normalized[valid]
        targets = targets[valid]
        dataset = _WindowDataset(normalized, targets, self.window_size)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        self.model_ = _GRUNet(input_size=normalized.shape[1], hidden_size=self.hidden_size, num_layers=self.num_layers, dropout=self.dropout, horizon_count=len(horizons))
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        self.model_.train()
        for _ in range(self.epochs):
            for batch_inputs, batch_targets in loader:
                batch_inputs = batch_inputs.float()
                batch_targets = batch_targets.float()
                optimizer.zero_grad()
                predictions = self.model_(batch_inputs)
                loss = criterion(predictions, batch_targets)
                loss.backward()
                optimizer.step()
        self.residual_std_ = {1: 1.0, 4: 1.5, 12: 2.0}
        return self

    def predict(self, frame: pd.DataFrame, horizons: list[int], target_col: str, feature_cols: list[str] | None = None) -> ForecastOutput:
        if torch is None or self.model_ is None or self.scaler_mean_ is None or self.scaler_std_ is None:
            return self.fallback_.predict(frame, horizons, target_col, feature_cols)
        features = self.feature_names_ or (feature_cols or select_feature_columns(frame, target_col))
        latest = frame[features + [target_col]].dropna().iloc[-self.window_size :].to_numpy(dtype=np.float32)
        normalized = self._normalize(latest)
        inputs = torch.tensor(normalized[None, :, :], dtype=torch.float32)
        self.model_.eval()
        with torch.no_grad():
            raw_predictions = self.model_(inputs).detach().cpu().numpy().reshape(-1)
        rows = []
        last_index = frame.index[-1]
        for idx, horizon in enumerate([1, 4, 12]):
            if horizon not in horizons:
                continue
            prediction = float(raw_predictions[idx])
            rows.append(
                {
                    "date": last_index + pd.Timedelta(weeks=horizon),
                    "horizon": horizon,
                    "forecast": prediction,
                    "lower": prediction - 1.96 * self.residual_std_.get(horizon, 1.0),
                    "upper": prediction + 1.96 * self.residual_std_.get(horizon, 1.0),
                }
            )
        return ForecastOutput(model_name=self.name, target_col=target_col, frame=pd.DataFrame(rows))
