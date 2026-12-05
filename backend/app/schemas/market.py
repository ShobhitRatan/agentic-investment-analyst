"""Pydantic schemas for market data. Single source of truth for the API and agents."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Period = Literal["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"]
Interval = Literal["1d", "1wk", "1mo"]


class DroppedRow(BaseModel):
    date: date
    reason: str


class Gap(BaseModel):
    start: date
    end: date
    missing_sessions: int


class SuspectReturn(BaseModel):
    date: date
    log_return: float
    robust_z: float


class DataQualityReport(BaseModel):
    """What the cleaning pipeline found and changed. Shown to agents and in the UI."""

    rows_in: int
    rows_out: int
    start: date | None = None
    end: date | None = None
    duplicates_dropped: int = 0
    empty_rows_dropped: int = 0
    invalid_rows_dropped: list[DroppedRow] = Field(default_factory=list)
    repaired_rows: int = 0
    filled_sessions: list[date] = Field(default_factory=list)
    gaps: list[Gap] = Field(default_factory=list)
    unexpected_sessions: list[date] = Field(default_factory=list)
    suspect_returns: list[SuspectReturn] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    is_usable: bool = True


class Bar(BaseModel):
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    filled: bool = False  # forward-filled over a short gap
    suspect: bool = False  # extreme return, possible bad tick


class MarketProfileOut(BaseModel):
    code: str
    name: str
    currency: str
    currency_symbol: str
    timezone: str
    benchmark: str
    alt_benchmark: str
    volatility_index: str


class HistoryResponse(BaseModel):
    ticker: str
    symbol: str
    market: str
    exchange: str
    currency: str
    currency_symbol: str
    interval: Interval
    period: Period
    source: str
    fetched_at: datetime
    bars: list[Bar]
    quality: DataQualityReport
