# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(slots=True)
class IngestionResult:
    source: str
    frame: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


class IngestionSource(ABC):
    name: str

    @abstractmethod
    def fetch(self) -> IngestionResult:
        raise NotImplementedError

    def normalize(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        normalized = frame.copy()
        if "date" in normalized.columns:
            normalized["date"] = pd.to_datetime(normalized["date"], utc=False)
            normalized = normalized.sort_values("date")
            normalized = normalized.drop_duplicates(subset=["date"], keep="last")
            normalized = normalized.set_index("date")
        elif not isinstance(normalized.index, pd.DatetimeIndex):
            normalized.index = pd.to_datetime(normalized.index, utc=False)
        normalized.index.name = "date"
        return normalized.sort_index()
