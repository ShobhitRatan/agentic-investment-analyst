"""Market profiles (US, India) and ticker -> market resolution.

Every market-specific value lives here. Nothing else in the codebase should hard-code a
benchmark, calendar, timezone, currency or cost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from app.config import get_settings


class MarketCode(StrEnum):
    US = "US"
    IN = "IN"


@dataclass(frozen=True)
class MarketProfile:
    code: MarketCode
    name: str
    calendar: str  # pandas_market_calendars name
    timezone: str
    currency: str
    currency_symbol: str
    benchmark: str  # Yahoo symbol of the main benchmark index
    alt_benchmark: str
    volatility_index: str
    risk_free_symbol: str | None  # Yahoo symbol with a yield quote, if one exists
    risk_free_fallback: float  # annual rate used when no live quote is available
    round_trip_cost_bps: float


def _build_profiles() -> dict[MarketCode, MarketProfile]:
    s = get_settings()
    return {
        MarketCode.US: MarketProfile(
            code=MarketCode.US,
            name="United States (NYSE / NASDAQ)",
            calendar="NYSE",
            timezone="America/New_York",
            currency="USD",
            currency_symbol="$",
            benchmark="^GSPC",
            alt_benchmark="SPY",
            volatility_index="^VIX",
            risk_free_symbol="^IRX",  # 13-week T-bill yield
            risk_free_fallback=s.risk_free_fallback_us,
            round_trip_cost_bps=s.round_trip_cost_bps_us,
        ),
        MarketCode.IN: MarketProfile(
            code=MarketCode.IN,
            name="India (NSE / BSE)",
            calendar="NSE",
            timezone="Asia/Kolkata",
            currency="INR",
            currency_symbol="\u20b9",  # Indian rupee sign
            benchmark="^NSEI",
            alt_benchmark="^BSESN",
            volatility_index="^INDIAVIX",
            risk_free_symbol=None,  # 91-day T-bill is not on Yahoo; use the configured fallback
            risk_free_fallback=s.risk_free_fallback_in,
            round_trip_cost_bps=s.round_trip_cost_bps_in,
        ),
    }


PROFILES: dict[MarketCode, MarketProfile] = _build_profiles()

# Index symbols that belong to the Indian market (everything else starting with ^ is treated as US).
_INDIA_INDEXES = {
    "^NSEI",
    "^BSESN",
    "^INDIAVIX",
    "^NSEBANK",
    "^CNXIT",
    "^NSMIDCP",
    "^CRSLDX",
}

# Letters, digits, and the characters real tickers use: BRK-B, M&M.NS, BAJAJ-AUTO.NS, ^NSEI
_SYMBOL_RE = re.compile(r"^\^?[A-Z0-9][A-Z0-9&\-]{0,19}(\.(NS|BO))?$")


class InvalidTickerError(ValueError):
    """Raised when a ticker string cannot be resolved to a supported market."""


@dataclass(frozen=True)
class ResolvedTicker:
    symbol: str  # provided symbol, e.g. "RELIANCE.NS"
    base: str  # symbol without exchange suffix, e.g. "RELIANCE"
    market: MarketCode
    exchange: str  # "NSE", "BSE", "US", or "INDEX"

    @property
    def profile(self) -> MarketProfile:
        return PROFILES[self.market]


def resolve_ticker(raw: str, market: MarketCode | None = None) -> ResolvedTicker:
    """Normalize a user-entered ticker and work out which market it belongs to.

    Rules:
      * ``.NS`` -> India/NSE, ``.BO`` -> India/BSE.
      * ``^...`` index symbols map by a known list (Indian indexes) else US.
      * A bare symbol is US unless ``market=IN`` is passed, in which case NSE is assumed.
    """
    symbol = raw.strip().upper()
    if not _SYMBOL_RE.match(symbol):
        raise InvalidTickerError(f"Unsupported ticker format: {raw!r}")

    if symbol.startswith("^"):
        idx_market = MarketCode.IN if symbol in _INDIA_INDEXES else MarketCode.US
        if market is not None and market != idx_market:
            raise InvalidTickerError(f"{symbol} is a {idx_market} index, not {market}")
        return ResolvedTicker(
            symbol=symbol, base=symbol, market=idx_market, exchange="INDEX"
        )

    if symbol.endswith((".NS", ".BO")):
        if market == MarketCode.US:
            raise InvalidTickerError(
                f"{symbol} is an Indian listing but market=US was requested"
            )
        base, suffix = symbol.rsplit(".", 1)
        return ResolvedTicker(
            symbol=symbol,
            base=base,
            market=MarketCode.IN,
            exchange="NSE" if suffix == "NS" else "BSE",
        )

    if market == MarketCode.IN:
        return ResolvedTicker(
            symbol=f"{symbol}.NS", base=symbol, market=MarketCode.IN, exchange="NSE"
        )

    return ResolvedTicker(
        symbol=symbol, base=symbol, market=MarketCode.US, exchange="US"
    )
