# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from .base import IngestionResult, IngestionSource


@dataclass(slots=True)
class ERSReportClient(IngestionSource):
    report_urls: list[str]
    name: str = "ers_reports"

    def fetch(self) -> IngestionResult:
        frames: list[pd.DataFrame] = []
        metadata: dict[str, Any] = {"reports": []}
        for url in self.report_urls:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            metadata["reports"].append(url)
            try:
                frames.append(pd.read_csv(pd.io.common.StringIO(response.text)))
            except Exception:
                frames.append(pd.DataFrame({"report_text": [response.text], "source_url": [url]}))
        if not frames:
            return IngestionResult(self.name, pd.DataFrame(), {"status": "no_reports_configured"})
        frame = pd.concat(frames, ignore_index=True, sort=False)
        return IngestionResult(self.name, self.normalize(frame), metadata)
