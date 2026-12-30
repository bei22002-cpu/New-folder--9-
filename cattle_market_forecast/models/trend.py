# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class TrendSignal:
    label: str
    probability: float
    pct_change: float


def classify_trend(pct_change: float, threshold_pct: float = 0.02) -> TrendSignal:
    magnitude = abs(pct_change)
    if pct_change > threshold_pct:
        label = "bullish"
    elif pct_change < -threshold_pct:
        label = "bearish"
    else:
        label = "sideways"
    scaled = np.clip((magnitude / max(threshold_pct, 1e-6)), 0, 3)
    probability = float(np.clip(0.5 + scaled / 6.0, 0.0, 0.99))
    if label == "sideways":
        probability = float(np.clip(1.0 - scaled / 4.0, 0.5, 0.95))
    return TrendSignal(label=label, probability=probability, pct_change=pct_change)
