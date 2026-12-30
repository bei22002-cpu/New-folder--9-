# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from pathlib import Path

from ..config import ProjectConfig
from ..paths import CACHE_DIR
from .cache import LocalCache
from .sample_data import build_sample_market_frame


def seed_sample_cache(config: ProjectConfig | None = None, cache_path: str | Path | None = None) -> Path:
    cache_file = Path(cache_path) if cache_path is not None else CACHE_DIR / "cattle_market_cache.sqlite3"
    cache = LocalCache(cache_file)
    frame = build_sample_market_frame()
    cache.save_frame("cattle_market_unified", "sample", frame, {"status": "seeded_sample"})
    return cache_file
