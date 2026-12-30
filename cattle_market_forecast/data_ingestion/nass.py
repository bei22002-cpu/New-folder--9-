# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from .base import IngestionResult, IngestionSource


@dataclass(slots=True)
class NASSQuickStatsClient(IngestionSource):
    api_key: str | None
    endpoint: str
    query: dict[str, Any]
    name: str = "nass_quick_stats"

    def fetch(self) -> IngestionResult:
        if not self.api_key:
            return IngestionResult(self.name, pd.DataFrame(), {"status": "missing_api_key"})
        params = dict(self.query)
        params["key"] = self.api_key
        response = requests.get(self.endpoint, params=params, timeout=30)
        response.raise_for_status()
        data = response.json().get("data", [])
        frame = pd.DataFrame(data)
        if not frame.empty and "year" in frame.columns:
            frame["date"] = pd.to_datetime(frame["year"].astype(str) + "-12-31")
        return IngestionResult(self.name, self.normalize(frame), {"status": "ok"})
