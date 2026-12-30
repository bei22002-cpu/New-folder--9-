# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import ProjectConfig
from .baselines import GradientBoostingForecaster, ProphetForecaster, SarimaxForecaster, SeasonalNaiveForecaster
from .deep_learning import GRUForecaster


@dataclass(slots=True)
class ModelRegistry:
    models: dict[str, Any]


def get_model_registry(config: ProjectConfig) -> ModelRegistry:
    modeling = config.modeling
    models = {
        "seasonal_naive": SeasonalNaiveForecaster(seasonal_period=modeling.get("seasonal_naive", {}).get("seasonal_period", 52)),
        "sarimax": SarimaxForecaster(order=tuple(modeling.get("sarimax", {}).get("order", [1, 1, 1])), seasonal_order=tuple(modeling.get("sarimax", {}).get("seasonal_order", [1, 0, 1, 52]))),
        "prophet": ProphetForecaster(),
        "xgboost": GradientBoostingForecaster(**modeling.get("xgboost", {})),
        "gru": GRUForecaster(**modeling.get("gru", {})),
    }
    return ModelRegistry(models=models)
