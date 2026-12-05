"""Parquet cache for raw provider responses (raw, so cleaning changes never need a re-fetch)."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


class ParquetCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, provider: str, symbol: str, interval: str, period: str) -> Path:
        # "^NSEI" and "M&M.NS" are not filesystem-safe everywhere
        safe = _UNSAFE.sub("_", symbol)
        return self.root / "prices" / provider / interval / f"{safe}__{period}.parquet"

    def get(
        self, provider: str, symbol: str, interval: str, period: str, ttl_seconds: int
    ) -> tuple[pd.DataFrame, float] | None:
        """Return (frame, fetched_at_epoch) if a fresh entry exists."""
        path = self._path(provider, symbol, interval, period)
        if not path.exists():
            return None
        fetched_at = path.stat().st_mtime
        if time.time() - fetched_at > ttl_seconds:
            return None
        try:
            return pd.read_parquet(path), fetched_at
        except Exception:  # corrupt / partially written file: treat as a miss
            path.unlink(missing_ok=True)
            return None

    def put(
        self,
        provider: str,
        symbol: str,
        interval: str,
        period: str,
        frame: pd.DataFrame,
    ) -> float:
        path = self._path(provider, symbol, interval, period)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp)
        tmp.replace(path)  # atomic on the same filesystem
        return path.stat().st_mtime
