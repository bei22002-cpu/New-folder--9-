# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from .base import IngestionResult, IngestionSource


@dataclass(slots=True)
class AMSMarketNewsClient(IngestionSource):
    endpoint: str
    params: dict[str, Any]
    name: str = "ams_market_news"

    def fetch(self) -> IngestionResult:
        response = requests.get(self.endpoint, params=self.params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        records = payload.get("results") or payload.get("data") or []
        frame = pd.DataFrame(records)
        if "report_date" in frame.columns:
            frame["date"] = pd.to_datetime(frame["report_date"])
        return IngestionResult(self.name, self.normalize(frame), {"status": "ok"})
