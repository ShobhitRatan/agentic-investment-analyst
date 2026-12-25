"""FeatureService: price history + benchmark + volatility index -> one feature frame.

History is fetched with an extra warm-up year so long-window features (SMA 200, 1-year
percentiles) are already valid at the start of the requested period; the output is then
trimmed back to that period.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from app.data.markets import MarketCode, ResolvedTicker
from app.data.provider import DataNotFoundError, ProviderUnavailableError
from app.data.service import MarketDataService
from app.features.indicators import add_indicators
from app.features.market import add_market_features
from app.features.volatility import ConeRow, add_volatility_features, volatility_cone
from app.schemas.market import DataQualityReport, Period

log = logging.getLogger(__name__)

# Fewer daily sessions than this = a recent listing: long-window features are missing.
SHORT_HISTORY_SESSIONS = 60

FETCH_PERIOD: dict[Period, Period] = {
    "1mo": "2y",
    "3mo": "2y",
    "6mo": "2y",
    "1y": "2y",
    "2y": "5y",
    "5y": "10y",
    "10y": "max",
    "max": "max",
}

PERIOD_OFFSET: dict[Period, pd.DateOffset | None] = {
    "1mo": pd.DateOffset(months=1),
    "3mo": pd.DateOffset(months=3),
    "6mo": pd.DateOffset(months=6),
    "1y": pd.DateOffset(years=1),
    "2y": pd.DateOffset(years=2),
    "5y": pd.DateOffset(years=5),
    "10y": pd.DateOffset(years=10),
    "max": None,
}


def build_features(
    prices: pd.DataFrame,
    benchmark_close: pd.Series | None = None,
    volatility_index_close: pd.Series | None = None,
) -> pd.DataFrame:
    """Cleaned OHLCV -> indicators + volatility + market-relative features."""
    out = add_indicators(prices)
    out = add_volatility_features(out)
    return add_market_features(out, benchmark_close, volatility_index_close)


def trim_to_period(frame: pd.DataFrame, period: Period) -> pd.DataFrame:
    offset = PERIOD_OFFSET[period]
    if offset is None or frame.empty:
        return frame
    cutoff = pd.Timestamp(frame.index[-1]) - offset
    trimmed: pd.DataFrame = frame[frame.index > cutoff]
    return trimmed


@dataclass
class FeatureResult:
    ticker: ResolvedTicker
    frame: pd.DataFrame  # trimmed to the requested period
    cone: list[ConeRow]  # computed on the full fetched history
    quality: DataQualityReport
    source: str
    fetched_at: datetime
    warnings: list[str] = field(default_factory=list)
    sessions: int = (
        0  # daily bars in the full fetched history (not just the trimmed period)
    )


class FeatureService:
    def __init__(self, market_data: MarketDataService) -> None:
        self.market_data = market_data

    async def get_features(
        self, raw_ticker: str, period: Period = "1y", market: MarketCode | None = None
    ) -> FeatureResult:
        fetch_period = FETCH_PERIOD[period]
        asset = await self.market_data.get_history(
            raw_ticker, fetch_period, "1d", market
        )
        profile = asset.ticker.profile
        warnings = list(asset.series.report.warnings)

        bench, vix = await asyncio.gather(
            self._reference_close(profile.benchmark, fetch_period, warnings),
            self._reference_close(profile.volatility_index, fetch_period, warnings),
        )
        prices = asset.series.frame
        if len(prices) < SHORT_HISTORY_SESSIONS:
            warnings.append(
                f"Only {len(prices)} trading sessions of history (recently listed?): indicators that need "
                "longer windows (SMA 200, 1-year percentiles, GARCH, the ML models) are unavailable, "
                "so results are less reliable."
            )
        frame = build_features(prices, bench, vix)
        return FeatureResult(
            ticker=asset.ticker,
            frame=trim_to_period(frame, period),
            cone=volatility_cone(prices["close"]),
            quality=asset.series.report,
            source=asset.source,
            fetched_at=asset.fetched_at,
            warnings=warnings,
            sessions=len(prices),
        )

    async def _reference_close(
        self, symbol: str, period: Period, warnings: list[str]
    ) -> pd.Series | None:
        """Benchmark / volatility index close. Failures become warnings, not errors."""
        try:
            result = await self.market_data.get_history(symbol, period, "1d")
        except (DataNotFoundError, ProviderUnavailableError) as exc:
            warnings.append(
                f"{symbol} unavailable; market-relative features skipped ({exc})."
            )
            return None
        if not result.series.report.is_usable:
            warnings.append(f"{symbol} data failed quality checks; features skipped.")
            return None
        close: pd.Series = result.series.frame["close"]
        return close
