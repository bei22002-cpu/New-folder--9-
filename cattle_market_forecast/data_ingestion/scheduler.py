# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ProjectConfig
from ..paths import CACHE_DIR
from .ams import AMSMarketNewsClient
from .cache import LocalCache
from .cme import CMEPublicFallbackClient
from .eia import EIAClient
from .ers import ERSReportClient
from .fred import FREDSeriesClient
from .nass import NASSQuickStatsClient
from .usdm import DroughtMonitorClient


@dataclass(slots=True)
class RefreshSummary:
    source: str
    rows: int
    status: str


def _merge_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for frame in frames:
        if frame.empty:
            continue
        current = frame.copy()
        if not isinstance(current.index, pd.DatetimeIndex):
            if "date" in current.columns:
                current["date"] = pd.to_datetime(current["date"], errors="coerce")
                current = current.set_index("date")
            else:
                continue
        current = current.sort_index()
        merged = current if merged is None else merged.merge(current, left_index=True, right_index=True, how="outer")
    if merged is None:
        return pd.DataFrame()
    merged.index.name = "date"
    return merged.sort_index()


def _sample_market_frame() -> pd.DataFrame:
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=260, freq="W-WED")
    base = np.linspace(115.0, 180.0, len(dates))
    cycle = np.sin(np.arange(len(dates)) / 8.0) * 5.0
    frame = pd.DataFrame(
        {
            "date": dates,
            "feeder_cattle": base + cycle + np.random.default_rng(42).normal(0, 2, len(dates)),
            "fed_cattle": base * 0.82 + cycle * 0.7 + np.random.default_rng(7).normal(0, 1.5, len(dates)),
            "regional_cash": base * 0.88 + cycle * 0.9 + np.random.default_rng(11).normal(0, 2, len(dates)),
            "corn": np.linspace(4.0, 6.5, len(dates)) + np.random.default_rng(1).normal(0, 0.15, len(dates)),
            "usd_index": np.linspace(95, 107, len(dates)) + np.random.default_rng(2).normal(0, 0.6, len(dates)),
            "rates": np.linspace(1.2, 4.8, len(dates)) + np.random.default_rng(3).normal(0, 0.1, len(dates)),
            "cpi_beef": np.linspace(240, 290, len(dates)) + np.random.default_rng(4).normal(0, 1.5, len(dates)),
            "diesel": np.linspace(2.5, 4.4, len(dates)) + np.random.default_rng(5).normal(0, 0.08, len(dates)),
            "drought_index": np.clip(np.sin(np.arange(len(dates)) / 10.0) * 0.4 + 0.6, 0, 1),
        }
    )
    return frame


def build_source_clients(config: ProjectConfig) -> list[Any]:
    sources = config.sources
    clients: list[Any] = []
    if sources.get("nass", {}).get("enabled", False):
        clients.append(
            NASSQuickStatsClient(
                api_key=None,
                endpoint=sources["nass"].get("endpoint", ""),
                query={"source_desc": "CATTLE"},
            )
        )
    if sources.get("ams", {}).get("enabled", False):
        clients.append(
            AMSMarketNewsClient(
                endpoint=sources["ams"].get("endpoint", ""),
                params={"format": "json"},
            )
        )
    if sources.get("ers", {}).get("enabled", False):
        clients.append(ERSReportClient(report_urls=sources["ers"].get("report_urls", [])))
    if sources.get("cme", {}).get("enabled", False):
        clients.append(CMEPublicFallbackClient(tickers=sources["cme"].get("tickers", {})))
    if sources.get("fred", {}).get("enabled", False):
        clients.append(FREDSeriesClient(series=sources["fred"].get("series", {})))
    if sources.get("usdm", {}).get("enabled", False):
        clients.append(DroughtMonitorClient(source_url=sources["usdm"].get("source_url", "https://droughtmonitor.unl.edu")))
    if sources.get("eia", {}).get("enabled", False):
        clients.append(EIAClient(api_key=None, series=sources["eia"].get("series", {})))
    return clients


def refresh_all_sources(config: ProjectConfig) -> pd.DataFrame:
    cache = LocalCache(CACHE_DIR / "cattle_market_cache.sqlite3")
    summaries: list[RefreshSummary] = []
    collected_frames: list[pd.DataFrame] = []
    for client in build_source_clients(config):
        try:
            result = client.fetch()
        except Exception as exc:  # noqa: BLE001
            summaries.append(RefreshSummary(source=client.name, rows=0, status=f"error:{exc.__class__.__name__}"))
            continue
        cache.save_frame(client.name, result.source, result.frame, result.metadata)
        if not result.frame.empty:
            collected_frames.append(result.frame)
        summaries.append(RefreshSummary(source=result.source, rows=len(result.frame), status=result.metadata.get("status", "ok")))
    unified_frame = _merge_frames(collected_frames)
    if not unified_frame.empty:
        cache.save_frame("cattle_market_unified", "unified", unified_frame, {"status": "merged"})
    if not summaries:
        summaries.append(RefreshSummary(source="sample", rows=len(_sample_market_frame()), status="generated"))
    return pd.DataFrame([summary.__dict__ for summary in summaries])


def load_market_frame(config: ProjectConfig) -> pd.DataFrame:
    cache = LocalCache(CACHE_DIR / "cattle_market_cache.sqlite3")
    frame = cache.load_frame("cattle_market_unified")
    if frame is not None and not frame.empty:
        return frame
    merged = _merge_frames([result.frame for result in [client.fetch() for client in build_source_clients(config)] if not result.frame.empty])
    if not merged.empty:
        return merged
    return _sample_market_frame().set_index("date")
