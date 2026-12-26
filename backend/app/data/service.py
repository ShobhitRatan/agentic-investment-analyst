"""MarketDataService: the single entry point the API and agents use for price data.

resolve ticker -> pick the provider for that market -> cache -> fetch (in a thread) -> clean.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from app.config import Settings
from app.data.cache import ParquetCache
from app.data.cleaning import CleanedSeries, clean_ohlcv
from app.data.markets import MarketCode, ResolvedTicker, resolve_ticker
from app.data.provider import MarketDataProvider, ReferenceDataProvider
from app.data.sessions import last_closed_session
from app.schemas.company import CompanyFacts
from app.schemas.fundamentals import Fundamentals, NewsItem, SearchResult
from app.schemas.market import Interval, Period

log = logging.getLogger(__name__)


@dataclass
class HistoryResult:
    ticker: ResolvedTicker
    series: CleanedSeries
    source: str
    fetched_at: datetime
    from_cache: bool


def build_provider(name: str, settings: Settings) -> MarketDataProvider:
    if name == "yahoo":
        from app.data.yahoo import YahooProvider

        return YahooProvider(settings.yahoo_max_concurrency, settings.yahoo_max_retries)
    raise ValueError(f"Unknown data provider {name!r} (available: yahoo)")


class MarketDataService:
    def __init__(
        self,
        settings: Settings,
        providers: dict[MarketCode, MarketDataProvider] | None = None,
        cache: ParquetCache | None = None,
    ) -> None:
        self.settings = settings
        if providers is None:
            providers = {
                MarketCode.US: build_provider(settings.data_provider_us, settings),
                MarketCode.IN: build_provider(settings.data_provider_in, settings),
            }
        self.providers = providers
        self.cache = cache or ParquetCache(settings.data_dir)
        self._memo: dict[tuple[str, str], tuple[float, Any]] = {}  # fundamentals / news, in memory

    async def get_history(
        self,
        raw_ticker: str,
        period: Period = "1y",
        interval: Interval = "1d",
        market: MarketCode | None = None,
    ) -> HistoryResult:
        ticker = resolve_ticker(raw_ticker, market)
        provider = self.providers[ticker.market]
        ttl = self.settings.cache_ttl_daily_seconds  # intervals here are all daily or longer

        cached = self.cache.get(provider.name, ticker.symbol, interval, period, ttl)
        if cached is not None and not self._new_session_since(ticker.market, interval, cached[1]):
            raw, fetched_epoch = cached
            from_cache = True
        else:
            raw = await asyncio.to_thread(provider.get_history, ticker.symbol, period, interval)
            fetched_epoch = self.cache.put(provider.name, ticker.symbol, interval, period, raw)
            from_cache = False

        # During trading hours the newest daily bar is unfinished: use the previous trading day instead.
        # Judged at fetch time, because a cached half-day bar stays a half-day bar after the close.
        finished = self._last_session(ticker.market, interval, fetched_epoch)
        if finished is not None and len(raw):
            raw = raw[pd.DatetimeIndex(raw.index).strftime("%Y-%m-%d") <= str(finished)]
        series = clean_ohlcv(
            raw,
            ticker.profile,
            interval,
            max_ffill_sessions=self.settings.max_ffill_sessions,
            outlier_z_threshold=self.settings.outlier_z_threshold,
            min_usable_rows=self.settings.min_usable_rows,
        )
        return HistoryResult(
            ticker=ticker,
            series=series,
            source=provider.name,
            fetched_at=datetime.fromtimestamp(fetched_epoch, tz=UTC),
            from_cache=from_cache,
        )

    @staticmethod
    def _last_session(market: MarketCode, interval: Interval, at: float) -> date | None:
        if interval != "1d":
            return None
        try:
            return last_closed_session(market, datetime.fromtimestamp(at, tz=UTC))
        except Exception:  # calendar unavailable: better all bars than none
            log.exception("no trading calendar for %s", market.value)
            return None

    def _new_session_since(self, market: MarketCode, interval: Interval, fetched: float) -> bool:
        now = self._last_session(market, interval, time.time())
        return now is not None and now != self._last_session(market, interval, fetched)

    # --- fundamentals and news (optional provider capability) ---------------------------------

    def _reference_provider(self, ticker: ResolvedTicker) -> ReferenceDataProvider | None:
        provider = self.providers[ticker.market]
        if hasattr(provider, "get_fundamentals") and hasattr(provider, "get_news"):
            return provider  # type: ignore[return-value]
        return None

    async def _memoized(self, key: tuple[str, str], ttl: int, fetch: Any) -> Any:
        hit = self._memo.get(key)
        if hit is not None and time.monotonic() - hit[0] < ttl:
            return hit[1]
        value = await asyncio.to_thread(fetch)
        self._memo[key] = (time.monotonic(), value)
        return value

    async def get_fundamentals(
        self, raw_ticker: str, market: MarketCode | None = None
    ) -> Fundamentals | None:
        """None when the market's provider has no fundamentals capability."""
        ticker = resolve_ticker(raw_ticker, market)
        provider = self._reference_provider(ticker)
        if provider is None:
            return None
        result: Fundamentals = await self._memoized(
            ("fundamentals", ticker.symbol),
            self.settings.cache_ttl_fundamentals_seconds,
            lambda: provider.get_fundamentals(ticker.symbol),
        )
        return result

    async def get_company_facts(
        self, raw_ticker: str, market: MarketCode | None = None
    ) -> CompanyFacts | None:
        """None when the market's provider cannot describe a company."""
        ticker = resolve_ticker(raw_ticker, market)
        fetch = getattr(self.providers[ticker.market], "get_company_facts", None)
        if fetch is None:
            return None
        facts: CompanyFacts = await self._memoized(
            ("company", ticker.symbol),
            self.settings.cache_ttl_fundamentals_seconds,
            lambda: fetch(ticker.symbol),
        )
        return facts

    async def get_news(self, raw_ticker: str, market: MarketCode | None = None) -> list[NewsItem] | None:
        """None when the market's provider has no news capability."""
        ticker = resolve_ticker(raw_ticker, market)
        provider = self._reference_provider(ticker)
        if provider is None:
            return None
        result: list[NewsItem] = await self._memoized(
            ("news", ticker.symbol),
            self.settings.cache_ttl_news_seconds,
            lambda: provider.get_news(ticker.symbol, self.settings.news_max_items),
        )
        return result

    async def search(
        self, query: str, market: MarketCode | None = None, limit: int = 8
    ) -> list[SearchResult] | None:
        """Listings matching a company name or symbol (None if no provider can search).

        Searches each market's provider once (US and India share Yahoo in the PoC), keeps only
        the requested market, and orders NSE before BSE for the same company.
        """
        q = " ".join(query.split())
        if len(q) < 1:
            return []
        searchers: dict[str, ReferenceDataProvider] = {}
        for code, provider in self.providers.items():
            if market is not None and code != market:
                continue
            if hasattr(provider, "search"):
                searchers.setdefault(provider.name, provider)  # type: ignore[arg-type]
        if not searchers:
            return None
        results: list[SearchResult] = []
        for name, searcher in searchers.items():
            found: list[SearchResult] = await self._memoized(
                ("search", f"{name}|{q.lower()}|{limit}"),
                self.settings.cache_ttl_search_seconds,
                lambda s=searcher: s.search(q, limit * 2),
            )
            results.extend(found)
        if market is not None:
            results = [r for r in results if r.market == market.value]
        unique: dict[str, SearchResult] = {}
        for r in results:
            unique.setdefault(r.symbol, r)
        # keep the provider's relevance order, but list a company's NSE line before its BSE line
        rank = {sym: i for i, sym in enumerate(unique)}

        def position(r: SearchResult) -> tuple[int, bool]:
            company = r.symbol.rsplit(".", 1)[0] if r.market == "IN" else r.symbol
            first = min(rank[s] for s in (f"{company}.NS", f"{company}.BO", r.symbol) if s in rank)
            return first, r.exchange == "BSE"

        return sorted(unique.values(), key=position)[:limit]
