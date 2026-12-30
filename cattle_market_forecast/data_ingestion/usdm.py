# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import requests

from .base import IngestionResult, IngestionSource


@dataclass(slots=True)
class DroughtMonitorClient(IngestionSource):
    source_url: str
    name: str = "us_drought_monitor"

    def fetch(self) -> IngestionResult:
        response = requests.get(self.source_url, timeout=30)
        response.raise_for_status()
        frame = pd.DataFrame(
            {
                "date": [pd.Timestamp.utcnow().normalize()],
                "drought_index": [1.0],
                "source_text": [response.text[:500]],
            }
        )
        return IngestionResult(self.name, self.normalize(frame), {"status": "ok"})
