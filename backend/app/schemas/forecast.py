"""Schemas for the forecast endpoint."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel

DISCLAIMER = (
    "Model output for research and education only. Not investment advice. Past patterns "
    "may not repeat; projected ranges can be wrong."
)


class SignalOut(BaseModel):
    horizon_days: int
    probs: dict[str, float]  # sell / hold / buy, sums to 1
    model_version: str
    oos_metrics: dict[str, Any]  # out-of-sample walk-forward metrics of this model


class GrowthBandOut(BaseModel):
    horizon_days: int
    label: str
    p10: float
    p50: float
    p90: float
    cagr_p50: float
    method: str


class VolForecastOut(BaseModel):
    model: str
    term_structure_20d: list[float]  # annualized vol for each of the next 20 sessions
    avg_vol: dict[str, float]  # "21" / "63" / "252" -> annualized vol over that horizon
    persistence: float
    long_run_vol: float | None


class RegimeOut(BaseModel):
    state: str
    probs: dict[str, float]
    model: str = "hmm-3state-filtered"


class ForecastResponse(BaseModel):
    ticker: str
    symbol: str
    market: str
    currency: str
    currency_symbol: str
    as_of: date
    signal: SignalOut | None
    growth: list[GrowthBandOut]
    growth_model_version: str | None
    volatility_forecast: VolForecastOut | None
    regime: RegimeOut | None
    warnings: list[str]
    disclaimer: str = DISCLAIMER
