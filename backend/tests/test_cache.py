import os
import time
from pathlib import Path

import pandas as pd

from app.data.cache import ParquetCache

from .conftest import make_ohlcv


def test_roundtrip_and_ttl(tmp_path: Path) -> None:
    cache = ParquetCache(tmp_path)
    df = make_ohlcv(["2024-01-23", "2024-01-24"], [10, 11], "Asia/Kolkata")
    assert cache.get("yahoo", "M&M.NS", "1d", "1y", ttl_seconds=60) is None

    cache.put("yahoo", "M&M.NS", "1d", "1y", df)
    hit = cache.get("yahoo", "M&M.NS", "1d", "1y", ttl_seconds=60)
    assert hit is not None
    pd.testing.assert_frame_equal(hit[0], df, check_freq=False)

    # age the file past the TTL
    path = next(tmp_path.rglob("*.parquet"))
    old = time.time() - 120
    os.utime(path, (old, old))
    assert cache.get("yahoo", "M&M.NS", "1d", "1y", ttl_seconds=60) is None


def test_symbols_are_filesystem_safe(tmp_path: Path) -> None:
    cache = ParquetCache(tmp_path)
    cache.put("yahoo", "^NSEI", "1d", "1y", make_ohlcv(["2024-01-23"], [1], "Asia/Kolkata"))
    names = [p.name for p in tmp_path.rglob("*.parquet")]
    assert names == ["_NSEI__1y.parquet"]


def test_corrupt_file_is_a_miss(tmp_path: Path) -> None:
    cache = ParquetCache(tmp_path)
    cache.put("yahoo", "AAPL", "1d", "1y", make_ohlcv(["2024-07-01"], [1], "America/New_York"))
    path = next(tmp_path.rglob("*.parquet"))
    path.write_bytes(b"not parquet")
    assert cache.get("yahoo", "AAPL", "1d", "1y", ttl_seconds=60) is None
    assert not path.exists()
