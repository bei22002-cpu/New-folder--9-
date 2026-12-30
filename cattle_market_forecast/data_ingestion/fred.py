# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import requests

from .base import IngestionResult, IngestionSource


@dataclass(slots=True)
class FREDSeriesClient(IngestionSource):
    series: dict[str, str]
    name: str = "fred_series"

    def fetch(self) -> IngestionResult:
        frames: list[pd.DataFrame] = []
        for alias, series_id in self.series.items():
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            frame = pd.read_csv(pd.io.common.StringIO(response.text))
            if frame.empty:
                continue
            frame = frame.rename(columns={series_id: alias, "DATE": "date"})
            frame["date"] = pd.to_datetime(frame["date"])
            frames.append(frame)
        if not frames:
            return IngestionResult(self.name, pd.DataFrame(), {"status": "no_series"})
        merged = frames[0]
        for other in frames[1:]:
            merged = merged.merge(other, on="date", how="outer")
        return IngestionResult(self.name, self.normalize(merged), {"status": "ok"})
