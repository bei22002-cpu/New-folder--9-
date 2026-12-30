# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import math
import random
import sqlite3
import statistics
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .config import ProjectConfig
from .paths import CACHE_DIR, ROOT

TARGET_COLUMNS = ["feeder_cattle", "fed_cattle", "regional_cash"]
FEATURE_COLUMNS = [
    "corn",
    "usd_index",
    "rates",
    "cpi_beef",
    "diesel",
    "drought_index",
    "placements",
    "marketings",
    "inventory_yoy",
    "live_cattle_futures",
]


@dataclass(slots=True)
class ForecastRow:
    target: str
    model: str
    horizon: int
    forecast: float
    lower: float
    upper: float
    trend_label: str
    trend_probability: float


@dataclass(slots=True)
class MetricsRow:
    model: str
    series: str
    mae: float
    rmse: float
    mape: float
    directional_accuracy: float
    trend_f1: float


def _cache_path() -> Path:
    return CACHE_DIR / "cattle_market_cache.sqlite3"


def _ensure_cache_dir() -> None:
    _cache_path().parent.mkdir(parents=True, exist_ok=True)


def _connection() -> sqlite3.Connection:
    _ensure_cache_dir()
    return sqlite3.connect(_cache_path())


def _generate_sample_rows(periods: int = 260) -> list[dict[str, Any]]:
    start = date.today() - timedelta(weeks=periods - 1)
    rng = random.Random(42)
    rows: list[dict[str, Any]] = []
    for index in range(periods):
        current_date = start + timedelta(weeks=index)
        base = 115.0 + (65.0 * index / max(periods - 1, 1))
        cycle = math.sin(index / 8.0) * 5.0
        feeder = base + cycle + rng.gauss(0, 2)
        fed = base * 0.82 + cycle * 0.7 + random.Random(7 + index).gauss(0, 1.5)
        cash = base * 0.88 + cycle * 0.9 + random.Random(11 + index).gauss(0, 2)
        corn = 4.0 + (2.5 * index / max(periods - 1, 1)) + random.Random(1 + index).gauss(0, 0.15)
        usd_index = 95.0 + (12.0 * index / max(periods - 1, 1)) + random.Random(2 + index).gauss(0, 0.6)
        rates = 1.2 + (3.6 * index / max(periods - 1, 1)) + random.Random(3 + index).gauss(0, 0.1)
        cpi_beef = 240.0 + (50.0 * index / max(periods - 1, 1)) + random.Random(4 + index).gauss(0, 1.5)
        diesel = 2.5 + (1.9 * index / max(periods - 1, 1)) + random.Random(5 + index).gauss(0, 0.08)
        drought_index = max(0.0, min(1.0, math.sin(index / 10.0) * 0.4 + 0.6))
        placements = 100.0 + math.sin(index / 11.0) * 8.0 + random.Random(6 + index).gauss(0, 2)
        marketings = 98.0 + math.cos(index / 9.0) * 6.0 + random.Random(8 + index).gauss(0, 2)
        inventory_yoy = 0.0 if index < 52 else (feeder - rows[index - 52]["feeder_cattle"]) / max(abs(rows[index - 52]["feeder_cattle"]), 1e-6)
        live_cattle_futures = fed + random.Random(9 + index).gauss(0.5, 0.8)
        rows.append(
            {
                "date": current_date.isoformat(),
                "feeder_cattle": feeder,
                "fed_cattle": fed,
                "regional_cash": cash,
                "corn": corn,
                "usd_index": usd_index,
                "rates": rates,
                "cpi_beef": cpi_beef,
                "diesel": diesel,
                "drought_index": drought_index,
                "placements": placements,
                "marketings": marketings,
                "inventory_yoy": inventory_yoy,
                "live_cattle_futures": live_cattle_futures,
            }
        )
    return rows


def seed_sample_cache(cache_path: str | Path | None = None) -> Path:
    path = Path(cache_path) if cache_path is not None else _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _generate_sample_rows()
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS market_rows (
                date TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            )
            """
        )
        connection.execute("DELETE FROM market_rows")
        connection.executemany(
            "INSERT INTO market_rows (date, payload) VALUES (?, ?)",
            [(row["date"], json.dumps(row)) for row in rows],
        )
    return path


def load_market_rows(config: ProjectConfig | None = None) -> list[dict[str, Any]]:
    path = _cache_path()
    if not path.exists():
        seed_sample_cache(path)
    with sqlite3.connect(path) as connection:
        rows = connection.execute("SELECT payload FROM market_rows ORDER BY date").fetchall()
    if not rows:
        seed_sample_cache(path)
        return load_market_rows(config)
    return [json.loads(row[0]) for row in rows]


def _with_time_features(row: dict[str, Any]) -> dict[str, Any]:
    current = row.copy()
    current_date = date.fromisoformat(current["date"])
    iso_week = current_date.isocalendar().week
    current["weekofyear"] = int(iso_week)
    current["month"] = current_date.month
    current["quarter"] = (current_date.month - 1) // 3 + 1
    current["year"] = current_date.year
    angle = 2.0 * math.pi * (current_date.timetuple().tm_yday / 365.25)
    current["season_sin"] = math.sin(angle)
    current["season_cos"] = math.cos(angle)
    return current


def build_feature_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    history: dict[str, list[float]] = {column: [] for column in TARGET_COLUMNS + FEATURE_COLUMNS}
    for row in rows:
        current = _with_time_features(row)
        for column, values in history.items():
            value = float(current.get(column, 0.0))
            for lag in (1, 4, 12, 52):
                if len(values) >= lag:
                    current[f"{column}_lag_{lag}"] = values[-lag]
                    current[f"{column}_roll_{lag}"] = statistics.fmean(values[-lag:])
                    current[f"{column}_diff_{lag}"] = value - values[-lag]
                else:
                    current[f"{column}_lag_{lag}"] = None
                    current[f"{column}_roll_{lag}"] = None
                    current[f"{column}_diff_{lag}"] = None
            values.append(value)
        current["feeder_fed_spread"] = current["feeder_cattle"] - current["fed_cattle"]
        current["basis_cash"] = current["live_cattle_futures"] - current["regional_cash"]
        current["feed_cost_proxy"] = current["feeder_cattle"] / max(current["corn"], 1e-6)
        current["drought_pressure"] = statistics.fmean(history["drought_index"][-4:]) if history["drought_index"] else current["drought_index"]
        current["corn_yoy"] = None if len(history["corn"]) <= 52 else (history["corn"][-1] - history["corn"][-53]) / max(abs(history["corn"][-53]), 1e-6)
        current["rates_change_4w"] = None if len(history["rates"]) <= 4 else history["rates"][-1] - history["rates"][-5]
        enriched.append(current)
    return enriched


def _seasonal_naive(history: list[float], horizon: int) -> float:
    if len(history) >= 52:
        index = -52 + (horizon - 1)
        if abs(index) <= len(history):
            return float(history[index])
    return float(history[-1])


def _moving_average(history: list[float], horizon: int) -> float:
    window = 4 if horizon <= 4 else 12
    return float(statistics.fmean(history[-window:]))


def _linear_trend(history: list[float], horizon: int) -> tuple[float, float]:
    window = min(12, len(history))
    values = history[-window:]
    x_values = list(range(window))
    x_mean = statistics.fmean(x_values)
    y_mean = statistics.fmean(values)
    denominator = sum((x - x_mean) ** 2 for x in x_values) or 1.0
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_values, values)) / denominator
    intercept = y_mean - slope * x_mean
    forecast = intercept + slope * (window - 1 + horizon)
    residuals = [y - (intercept + slope * x) for x, y in zip(x_values, values)]
    sigma = statistics.pstdev(residuals) if len(residuals) > 1 else 1.0
    return float(forecast), float(max(sigma, 1.0))


def _trend_label(pct_change: float, threshold_pct: float) -> str:
    if pct_change > threshold_pct:
        return "bullish"
    if pct_change < -threshold_pct:
        return "bearish"
    return "sideways"


def _trend_probability(pct_change: float, threshold_pct: float) -> float:
    magnitude = abs(pct_change)
    scaled = min(max(magnitude / max(threshold_pct, 1e-6), 0.0), 3.0)
    if magnitude <= threshold_pct:
        return float(min(max(1.0 - scaled / 4.0, 0.5), 0.95))
    return float(min(max(0.5 + scaled / 6.0, 0.0), 0.99))


def forecast_series(history: list[float], horizons: list[int], model_name: str) -> list[ForecastRow]:
    rows: list[ForecastRow] = []
    last_value = history[-1]
    for horizon in horizons:
        if model_name == "seasonal_naive":
            forecast = _seasonal_naive(history, horizon)
            residual = 3.0
        elif model_name == "moving_average":
            forecast = _moving_average(history, horizon)
            residual = 4.0
        else:
            forecast, residual = _linear_trend(history, horizon)
        pct_change = (forecast - last_value) / max(abs(last_value), 1e-6)
        label = _trend_label(pct_change, 0.02)
        rows.append(
            ForecastRow(
                target="",
                model=model_name,
                horizon=horizon,
                forecast=forecast,
                lower=forecast - 1.96 * residual,
                upper=forecast + 1.96 * residual,
                trend_label=label,
                trend_probability=_trend_probability(pct_change, 0.02),
            )
        )
    return rows


def _mae(y_true: list[float], y_pred: list[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / max(len(y_true), 1)


def _rmse(y_true: list[float], y_pred: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / max(len(y_true), 1))


def _mape(y_true: list[float], y_pred: list[float]) -> float:
    return sum(abs((a - b) / max(abs(a), 1e-6)) for a, b in zip(y_true, y_pred)) / max(len(y_true), 1) * 100.0


def _directional_accuracy(y_true: list[float], y_pred: list[float], baseline: float) -> float:
    true_direction = [math.copysign(1.0, value - baseline) if value != baseline else 0.0 for value in y_true]
    pred_direction = [math.copysign(1.0, value - baseline) if value != baseline else 0.0 for value in y_pred]
    matches = sum(1 for a, b in zip(true_direction, pred_direction) if a == b)
    return matches / max(len(true_direction), 1)


def _trend_f1(y_true: list[float], y_pred: list[float], baseline: float, threshold_pct: float) -> float:
    true_labels = [_trend_label((value - baseline) / max(abs(baseline), 1e-6), threshold_pct) for value in y_true]
    pred_labels = [_trend_label((value - baseline) / max(abs(baseline), 1e-6), threshold_pct) for value in y_pred]
    labels = ["bullish", "bearish", "sideways"]
    scores = []
    for label in labels:
        tp = sum(1 for a, b in zip(true_labels, pred_labels) if a == label and b == label)
        fp = sum(1 for a, b in zip(true_labels, pred_labels) if a != label and b == label)
        fn = sum(1 for a, b in zip(true_labels, pred_labels) if a == label and b != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        if precision + recall:
            scores.append(2 * precision * recall / (precision + recall))
        else:
            scores.append(0.0)
    return sum(scores) / len(scores)


def run_backtest(config: ProjectConfig) -> list[MetricsRow]:
    rows = build_feature_rows(load_market_rows(config))
    horizons = list(config.backtest.get("horizons", [1, 4, 12]))
    max_horizon = max(horizons)
    initial_train_weeks = int(config.backtest.get("initial_train_weeks", 156))
    step_weeks = int(config.backtest.get("step_weeks", 4))
    max_folds = int(config.backtest.get("max_folds", 8))
    models = ["seasonal_naive", "moving_average", "linear_trend"]
    target_series = list(config.project.get("target_series", TARGET_COLUMNS))
    metrics: list[MetricsRow] = []
    for target in target_series:
        series = [float(row[target]) for row in rows]
        for model_name in models:
            fold_rows: list[dict[str, float]] = []
            cutoff = initial_train_weeks
            folds = 0
            while cutoff + max_horizon < len(series) and folds < max_folds:
                train_history = series[:cutoff]
                actual_values: list[float] = []
                predicted_values: list[float] = []
                forecast_rows = forecast_series(train_history, horizons, model_name)
                forecast_map = {row.horizon: row for row in forecast_rows}
                for horizon in horizons:
                    actual_values.append(series[cutoff + horizon - 1])
                    predicted_values.append(forecast_map[horizon].forecast)
                baseline = train_history[-1]
                fold_rows.append(
                    {
                        "mae": _mae(actual_values, predicted_values),
                        "rmse": _rmse(actual_values, predicted_values),
                        "mape": _mape(actual_values, predicted_values),
                        "directional_accuracy": _directional_accuracy(actual_values, predicted_values, baseline),
                        "trend_f1": _trend_f1(actual_values, predicted_values, baseline, float(config.project.get("trend_threshold_pct", 0.02))),
                    }
                )
                cutoff += step_weeks
                folds += 1
            if fold_rows:
                metrics.append(
                    MetricsRow(
                        model=model_name,
                        series=target,
                        mae=sum(row["mae"] for row in fold_rows) / len(fold_rows),
                        rmse=sum(row["rmse"] for row in fold_rows) / len(fold_rows),
                        mape=sum(row["mape"] for row in fold_rows) / len(fold_rows),
                        directional_accuracy=sum(row["directional_accuracy"] for row in fold_rows) / len(fold_rows),
                        trend_f1=sum(row["trend_f1"] for row in fold_rows) / len(fold_rows),
                    )
                )
    return metrics


def build_dashboard_html(config: ProjectConfig) -> str:
    rows = build_feature_rows(load_market_rows(config))
    horizons = list(config.backtest.get("horizons", [1, 4, 12]))
    threshold_pct = float(config.project.get("trend_threshold_pct", 0.02))
    target_series = list(config.project.get("target_series", TARGET_COLUMNS))
    model_name = "linear_trend"
    sections: list[str] = []
    for target in target_series:
        series = [float(row[target]) for row in rows]
        latest = series[-1]
        forecast_rows = forecast_series(series, horizons, model_name)
        forecast_table = "".join(
            f"<tr><td>{row.horizon}</td><td>{row.forecast:.2f}</td><td>{row.lower:.2f}</td><td>{row.upper:.2f}</td><td>{row.trend_label}</td></tr>"
            for row in forecast_rows
        )
        history = series[-104:]
        history_points = " ".join(f"{i * 4},{300 - min(max(value, 0), 400) * 0.7:.1f}" for i, value in enumerate(history))
        sections.append(
            f"""
            <section class='panel'>
              <h2>{target.replace('_', ' ').title()}</h2>
              <p class='metric'>Latest price: {latest:.2f}</p>
              <svg viewBox='0 0 420 320' class='chart'>
                <polyline fill='none' stroke='#1f6feb' stroke-width='2' points='{history_points}' />
              </svg>
              <table>
                <thead><tr><th>Horizon</th><th>Forecast</th><th>Lower</th><th>Upper</th><th>Trend</th></tr></thead>
                <tbody>{forecast_table}</tbody>
              </table>
            </section>
            """
        )
    metrics_rows = run_backtest(config)
    metrics_table = "".join(
        f"<tr><td>{row.model}</td><td>{row.series}</td><td>{row.mae:.2f}</td><td>{row.rmse:.2f}</td><td>{row.mape:.2f}</td><td>{row.directional_accuracy:.2f}</td><td>{row.trend_f1:.2f}</td></tr>"
        for row in metrics_rows
    )
    return f"""<!doctype html>
<html lang='en'>
<head>
<meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>Cattle Market Forecast</title>
<style>
  :root {{ color-scheme: light; --bg: #0f172a; --panel: #111827; --text: #e5e7eb; --muted: #9ca3af; --accent: #1f6feb; }}
  body {{ margin: 0; font-family: Segoe UI, Arial, sans-serif; background: linear-gradient(135deg, #0f172a, #111827 55%, #1f2937); color: var(--text); }}
  header {{ padding: 28px 32px; }}
  h1 {{ margin: 0 0 8px 0; font-size: 32px; }}
  .sub {{ color: var(--muted); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; padding: 0 24px 24px; }}
  .panel {{ background: rgba(17,24,39,0.92); border: 1px solid rgba(148,163,184,0.18); border-radius: 18px; padding: 18px; box-shadow: 0 20px 40px rgba(0,0,0,0.2); }}
  .metric {{ font-size: 18px; }}
  .chart {{ width: 100%; height: 220px; background: rgba(255,255,255,0.03); border-radius: 12px; margin: 12px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ padding: 8px; border-bottom: 1px solid rgba(148,163,184,0.14); text-align: left; }}
  .metrics {{ padding: 0 24px 32px; }}
</style>
</head>
<body>
<header>
  <h1>Cattle Market Forecast</h1>
  <div class='sub'>Offline sample-data dashboard generated by the pure-Python runtime. Threshold: {threshold_pct:.2%}</div>
</header>
<div class='grid'>
  {''.join(sections)}
</div>
<div class='metrics panel' style='margin: 0 24px 32px;'>
  <h2>Backtest Accuracy</h2>
  <table>
    <thead><tr><th>Model</th><th>Series</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>Directional Accuracy</th><th>Trend F1</th></tr></thead>
    <tbody>{metrics_table}</tbody>
  </table>
</div>
</body>
</html>"""


def write_dashboard_report(config: ProjectConfig, output_path: str | Path | None = None) -> Path:
    path = Path(output_path) if output_path is not None else ROOT / "reports" / "dashboard.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_dashboard_html(config), encoding="utf-8")
    return path


def format_metrics_table(metrics: list[MetricsRow]) -> str:
    headers = ["model", "series", "mae", "rmse", "mape", "directional_accuracy", "trend_f1"]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in metrics:
        lines.append(
            " | ".join(
                [
                    row.model,
                    row.series,
                    f"{row.mae:.2f}",
                    f"{row.rmse:.2f}",
                    f"{row.mape:.2f}",
                    f"{row.directional_accuracy:.2f}",
                    f"{row.trend_f1:.2f}",
                ]
            )
        )
    return "\n".join(lines)


def format_feature_preview(rows: list[dict[str, Any]], limit: int = 5) -> str:
    preview = rows[-limit:]
    columns = ["date", "feeder_cattle", "fed_cattle", "regional_cash", "feeder_fed_spread", "basis_cash"]
    lines = [" | ".join(columns), " | ".join(["---"] * len(columns))]
    for row in preview:
        lines.append(
            " | ".join(
                [
                    str(row.get(column, "")) if not isinstance(row.get(column, ""), float) else f"{row.get(column, 0.0):.2f}"
                    for column in columns
                ]
            )
        )
    return "\n".join(lines)
