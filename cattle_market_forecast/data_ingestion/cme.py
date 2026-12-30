# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yfinance as yf

from .base import IngestionResult, IngestionSource


@dataclass(slots=True)
class CMEPublicFallbackClient(IngestionSource):
    tickers: dict[str, str]
    period: str = "max"
    interval: str = "1wk"
    name: str = "cme_public_fallback"

    def fetch(self) -> IngestionResult:
        frames: list[pd.DataFrame] = []
        for series_name, ticker in self.tickers.items():
            history = yf.download(ticker, period=self.period, interval=self.interval, auto_adjust=True, progress=False)
            if history.empty:
                continue
            frame = history[["Close"]].rename(columns={"Close": series_name}).reset_index()
            frames.append(frame)
        if not frames:
            return IngestionResult(self.name, pd.DataFrame(), {"status": "no_quotes"})
        frame = frames[0]
        for other in frames[1:]:
            frame = frame.merge(other, on="Date", how="outer")
        frame = frame.rename(columns={"Date": "date"})
        return IngestionResult(self.name, self.normalize(frame), {"status": "ok"})
