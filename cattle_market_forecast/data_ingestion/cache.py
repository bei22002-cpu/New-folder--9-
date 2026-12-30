# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


class LocalCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    cache_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def save_frame(self, cache_key: str, source: str, frame: pd.DataFrame, metadata: dict[str, Any] | None = None) -> None:
        payload = frame.reset_index().to_json(orient="records", date_format="iso")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO frames (cache_key, source, payload, metadata, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(cache_key) DO UPDATE SET
                    source = excluded.source,
                    payload = excluded.payload,
                    metadata = excluded.metadata,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (cache_key, source, payload, json.dumps(metadata or {})),
            )

    def load_frame(self, cache_key: str) -> pd.DataFrame | None:
        with self._connect() as connection:
            row = connection.execute("SELECT payload FROM frames WHERE cache_key = ?", (cache_key,)).fetchone()
        if row is None:
            return None
        records = json.loads(row[0])
        if not records:
            return pd.DataFrame()
        frame = pd.DataFrame.from_records(records)
        if "date" in frame.columns:
            frame["date"] = pd.to_datetime(frame["date"], utc=False)
            frame = frame.set_index("date")
        return frame.sort_index()
