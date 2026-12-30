# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import requests

from .base import IngestionResult, IngestionSource


@dataclass(slots=True)
class EIAClient(IngestionSource):
    api_key: str | None
    series: dict[str, str]
    name: str = "eia_series"

    def fetch(self) -> IngestionResult:
        if not self.api_key:
            return IngestionResult(self.name, pd.DataFrame(), {"status": "missing_api_key"})
        frames: list[pd.DataFrame] = []
        for alias, series_id in self.series.items():
            url = f"https://api.eia.gov/v2/seriesid/{series_id}/data/"
            response = requests.get(url, params={"api_key": self.api_key}, timeout=30)
            response.raise_for_status()
            payload = response.json()
            records = payload.get("response", {}).get("data", [])
            frame = pd.DataFrame(records)
            if frame.empty:
                continue
            value_column = next((column for column in frame.columns if column.lower() in {"value", "price"}), None)
            if value_column is None:
                value_column = frame.columns[-1]
            frame = frame.rename(columns={value_column: alias})
            if "period" in frame.columns:
                frame["date"] = pd.to_datetime(frame["period"], errors="coerce")
            frames.append(frame[["date", alias]].copy())
        if not frames:
            return IngestionResult(self.name, pd.DataFrame(), {"status": "no_series"})
        merged = frames[0]
        for other in frames[1:]:
            merged = merged.merge(other, on="date", how="outer")
        return IngestionResult(self.name, self.normalize(merged), {"status": "ok"})
