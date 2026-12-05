"""The data-provider interface. Every data source (Yahoo now, paid APIs later) implements it."""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from app.schemas.fundamentals import Fundamentals, NewsItem, SearchResult
from app.schemas.market import Interval, Period


class DataNotFoundError(LookupError):
    """The provider has no data for this symbol (delisted, typo, unsupported)."""


class ProviderUnavailableError(RuntimeError):
    """The provider failed after retries (rate limit, network, outage)."""


class MarketDataProvider(Protocol):
    name: str

    def get_history(
        self, symbol: str, period: Period, interval: Interval
    ) -> pd.DataFrame:
        """Return raw OHLCV.

        Contract: DatetimeIndex (tz-aware in exchange time, or naive dates), columns
        ``Open, High, Low, Close, Volume``, prices adjusted for splits and dividends.
        Raises ``DataNotFoundError`` or ``ProviderUnavailableError``.
        """
        ...


class ReferenceDataProvider(Protocol):
    """Optional capability: fundamentals and news. Providers without it are skipped."""

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        """Normalized fundamentals (ratios as decimals). Raises like ``get_history``."""
        ...

    def get_news(self, symbol: str, limit: int) -> list[NewsItem]:
        """Most recent headlines first. Raises like ``get_history``."""
        ...

    def search(self, query: str, limit: int) -> list[SearchResult]:
        """US and Indian listings matching a company name or symbol, best match first."""
        ...
