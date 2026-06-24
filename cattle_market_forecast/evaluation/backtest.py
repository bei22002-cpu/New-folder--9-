from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..config import ProjectConfig
from ..features.pipeline import build_feature_frame
from ..models.base import ForecastOutput
from ..models.trend import classify_trend
from .metrics import directional_accuracy, mae, mape, rmse, trend_f1


@dataclass(slots=True)
class BacktestResults:
    metrics: pd.DataFrame
    predictions: pd.DataFrame


def _fold_cutoffs(frame: pd.DataFrame, initial_train_weeks: int, step_weeks: int, max_folds: int) -> list[int]:
    cutoffs: list[int] = []
    cutoff = initial_train_weeks
    while cutoff + step_weeks <= len(frame) and len(cutoffs) < max_folds:
        cutoffs.append(cutoff)
        cutoff += step_weeks
    return cutoffs


def run_backtest(config: ProjectConfig, registry: Any) -> BacktestResults:
    frame = build_feature_frame(config)
    horizons = list(config.backtest.get("horizons", [1, 4, 12]))
    cutoffs = _fold_cutoffs(
        frame,
        initial_train_weeks=config.backtest.get("initial_train_weeks", 156),
        step_weeks=config.backtest.get("step_weeks", 4),
        max_folds=config.backtest.get("max_folds", 8),
    )
    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    target_series = config.project.get("target_series", ["feeder_cattle", "fed_cattle", "regional_cash"])
    for target_col in target_series:
        if target_col not in frame.columns:
            continue
        feature_cols = [column for column in frame.columns if column != target_col]
        for model_name, model in registry.models.items():
            fold_metrics: list[dict[str, float]] = []
            for fold_number, cutoff in enumerate(cutoffs, start=1):
                train_frame = frame.iloc[:cutoff].copy()
                test_frame = frame.iloc[cutoff : cutoff + max(horizons)].copy()
                if test_frame.empty:
                    continue
                fitted = model.fit(train_frame, target_col=target_col, feature_cols=feature_cols)
                output = fitted.predict(train_frame, horizons=horizons, target_col=target_col, feature_cols=feature_cols)
                _append_predictions(prediction_rows, output, target_col, model_name, fold_number)
                actual_values = test_frame[target_col].iloc[[h - 1 for h in horizons if h - 1 < len(test_frame)]].to_numpy(dtype=float)
                predicted_values = output.frame.set_index("horizon").reindex([h for h in horizons if h - 1 < len(test_frame)])["forecast"].to_numpy(dtype=float)
                if len(actual_values) == 0:
                    continue
                fold_metrics.append(
                    {
                        "mae": mae(actual_values, predicted_values),
                        "rmse": rmse(actual_values, predicted_values),
                        "mape": mape(actual_values, predicted_values),
                        "directional_accuracy": directional_accuracy(actual_values, predicted_values),
                        "trend_f1": trend_f1(
                            np.diff(np.concatenate([[train_frame[target_col].iloc[-1]], actual_values])) / np.clip(np.abs(train_frame[target_col].iloc[-1]), 1e-6, None),
                            np.diff(np.concatenate([[train_frame[target_col].iloc[-1]], predicted_values])) / np.clip(np.abs(train_frame[target_col].iloc[-1]), 1e-6, None),
                            threshold_pct=config.project.get("trend_threshold_pct", 0.02),
                        ),
                    }
                )
            if fold_metrics:
                metric_rows.append(
                    {
                        "model": model_name,
                        "series": target_col,
                        **{key: float(np.mean([row[key] for row in fold_metrics])) for key in fold_metrics[0].keys()},
                    }
                )
    metrics_frame = pd.DataFrame(metric_rows)
    predictions_frame = pd.DataFrame(prediction_rows)
    return BacktestResults(metrics=metrics_frame, predictions=predictions_frame)


def _append_predictions(rows: list[dict[str, Any]], output: ForecastOutput, series: str, model: str, fold: int) -> None:
    for record in output.frame.to_dict(orient="records"):
        predicted_change = (record["forecast"] - record.get("base", record["forecast"])) / max(abs(record["forecast"]), 1e-6)
        trend = classify_trend(predicted_change)
        rows.append(
            {
                "model": model,
                "series": series,
                "fold": fold,
                **record,
                "trend_label": trend.label,
                "trend_probability": trend.probability,
            }
        )
