"""Schemas for indicator and volatility endpoints.

Time series are columnar (one shared `dates` list + one list per column) because that is
the shape D3 charts consume, and it is far smaller than one object per day.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel

from app.schemas.market import DataQualityReport, Period

Regime = Literal["low", "normal", "high", "crisis"]


class FeatureResponseBase(BaseModel):
    ticker: str
    symbol: str
    market: str
    currency: str
    currency_symbol: str
    period: Period
    source: str
    fetched_at: datetime
    warnings: list[str]
    quality: DataQualityReport


class IndicatorsResponse(FeatureResponseBase):
    dates: list[date]
    series: dict[str, list[float | None]]


class VolatilitySnapshot(BaseModel):
    as_of: date
    hv_20: float | None
    hv_60: float | None
    parkinson_20: float | None
    garman_klass_20: float | None
    ewma_vol: float | None
    downside_vol_60: float | None
    atr_pct: float | None
    hv_20_pct_1y: float | None
    hv_ratio_20_60: float | None
    regime: Regime | None
    volidx_level: float | None
    volidx_pct_1y: float | None
    # Recent listings: windows longer than the history are not applicable (their fields are null)
    history_sessions: int = 0  # daily bars available in total
    short_history: bool = False  # fewer than SHORT_HISTORY_SESSIONS (a recent IPO)
    hv_since_listing: float | None = None  # annualized, all days; only when hv_20 is not applicable


class ConePoint(BaseModel):
    window: int
    min: float
    p25: float
    median: float
    p75: float
    max: float
    current: float
    observations: int


class VolatilityResponse(FeatureResponseBase):
    snapshot: VolatilitySnapshot
    cone: list[ConePoint]
    dates: list[date]
    series: dict[str, list[float | None]]
    regimes: list[Regime | None]
