"""Load cached daily closes for the index universe, fetching any that are missing."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from app.data.provider import MarketDataProvider

log = logging.getLogger(__name__)
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def _safe(symbol: str) -> str:
    return _UNSAFE.sub("_", symbol)


def _read_close(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    if "Close" not in frame.columns or frame.empty:
        return None
    close = frame["Close"].astype(float)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index()


def cached_close(symbol: str, directories: list[Path]) -> pd.Series | None:
    """Prefer the longest cached history for this symbol."""
    best: pd.Series | None = None
    for directory in directories:
        for period in ("10y", "max", "5y", "2y"):
            close = _read_close(directory / "prices" / "yahoo" / "1d" / f"{_safe(symbol)}__{period}.parquet")
            if close is None:
                continue
            if best is None or close.index.min() < best.index.min():
                best = close
    return best


_BUNDLED: pd.DataFrame | None = None


def bundled_close(symbol: str) -> pd.Series | None:
    """Closes shipped with the app, used when the local price cache is empty."""
    global _BUNDLED
    if _BUNDLED is None:
        path = Path(__file__).resolve().parent.parent / "seed" / "closes.parquet"
        if not path.exists():
            _BUNDLED = pd.DataFrame()
        else:
            frame = pd.read_parquet(path)
            frame.index = pd.to_datetime(frame.index).tz_localize(None)
            _BUNDLED = frame.sort_index()
    if _BUNDLED.empty or symbol not in _BUNDLED.columns:
        return None
    close = _BUNDLED[symbol].dropna().astype(float)
    return close if len(close) else None


def load_closes(
    symbols: list[str],
    directories: list[Path],
    provider: MarketDataProvider | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Daily closes, one column per symbol. Missing names are fetched when a provider is given."""
    columns: dict[str, pd.Series] = {}
    for symbol in symbols:
        close = cached_close(symbol, directories)
        if close is None:
            close = bundled_close(symbol)
        if close is None and provider is not None and cache_dir is not None:
            try:
                raw = provider.get_history(symbol, "10y", "1d")
                path = cache_dir / "prices" / "yahoo" / "1d" / f"{_safe(symbol)}__10y.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                raw.to_parquet(path)
                close = raw["Close"].astype(float)
                close.index = pd.to_datetime(close.index).tz_localize(None)
            except Exception as exc:  # noqa: BLE001 - one missing stock should not stop the portfolio
                log.info("portfolio: no prices for %s (%s)", symbol, exc)
                continue
        if close is not None and len(close) > 0:
            columns[symbol] = close
    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(columns).sort_index()
