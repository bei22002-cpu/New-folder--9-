from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.clip(np.abs(y_true), 1e-6, None)
    return float(np.mean(np.abs((y_true - y_pred) / denominator)) * 100)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_direction = np.sign(np.diff(np.concatenate([[y_true[0]], y_true])))
    pred_direction = np.sign(np.diff(np.concatenate([[y_pred[0]], y_pred])))
    return float(np.mean(true_direction == pred_direction))


def trend_labels(pct_change: np.ndarray, threshold_pct: float) -> np.ndarray:
    labels = np.where(pct_change > threshold_pct, "bullish", np.where(pct_change < -threshold_pct, "bearish", "sideways"))
    return labels


def trend_f1(y_true_change: np.ndarray, y_pred_change: np.ndarray, threshold_pct: float) -> float:
    y_true_labels = trend_labels(y_true_change, threshold_pct)
    y_pred_labels = trend_labels(y_pred_change, threshold_pct)
    return float(f1_score(y_true_labels, y_pred_labels, average="macro"))
