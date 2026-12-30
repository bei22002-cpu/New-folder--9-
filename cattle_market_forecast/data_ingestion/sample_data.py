# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import numpy as np
import pandas as pd


def build_sample_market_frame(periods: int = 260) -> pd.DataFrame:
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=periods, freq="W-WED")
    base = np.linspace(115.0, 180.0, len(dates))
    cycle = np.sin(np.arange(len(dates)) / 8.0) * 5.0
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "date": dates,
            "feeder_cattle": base + cycle + rng.normal(0, 2, len(dates)),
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
    frame["placements"] = 100 + np.sin(np.arange(len(dates)) / 11.0) * 8 + np.random.default_rng(6).normal(0, 2, len(dates))
    frame["marketings"] = 98 + np.cos(np.arange(len(dates)) / 9.0) * 6 + np.random.default_rng(8).normal(0, 2, len(dates))
    frame["inventory_yoy"] = frame["feeder_cattle"].pct_change(52).fillna(0)
    frame["live_cattle_futures"] = frame["fed_cattle"] + np.random.default_rng(9).normal(0.5, 0.8, len(dates))
    return frame.set_index("date")
