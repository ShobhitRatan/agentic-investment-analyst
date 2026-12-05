"""Normalized company fundamentals and news. Ratios are decimals (0.25 = 25%)."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel


class Fundamentals(BaseModel):
    symbol: str
    name: str | None = None
    quote_type: str | None = None  # EQUITY, ETF, INDEX, ...
    sector: str | None = None
    industry: str | None = None
    currency: str | None = None
    market_cap: float | None = None
    trailing_pe: float | None = None
    forward_pe: float | None = None
    price_to_book: float | None = None
    profit_margin: float | None = None
    return_on_equity: float | None = None
    debt_to_equity: float | None = None  # ratio, e.g. 0.84 (not 84%)
    revenue_growth: float | None = None  # year over year
    earnings_growth: float | None = None
    free_cash_flow: float | None = None  # in `currency`
    dividend_yield: float | None = None
    next_earnings_date: date | None = None
    source: str = ""

    @property
    def is_equity(self) -> bool:
        return (self.quote_type or "").upper() == "EQUITY"


class SearchResult(BaseModel):
    """A listing that matches a company name or symbol query."""

    symbol: str  # ready to use anywhere a ticker is accepted, e.g. "ANT", "TCS.NS"
    name: str
    exchange: str  # display name, e.g. "NASDAQ", "NSE"
    market: str  # "US" or "IN"
    quote_type: str  # EQUITY, ETF, INDEX


class NewsItem(BaseModel):
    title: str
    publisher: str | None = None
    url: str | None = None
    published_at: datetime | None = None
    summary: str | None = None
