"""Schemas for the backtest endpoints."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from app.data.markets import MarketCode
from app.schemas.market import Period

StrategyName = Literal[
    "buy_and_hold",
    "sma_cross",
    "momentum_12_1",
    "rsi_reversion",
    "trend_vol_filter",
    "vol_target",
    "ml_signal",
    "ppo_sizing",
]

BACKTEST_DISCLAIMER = (
    "Historical simulation for research and education only. Not investment advice. "
    "Past performance does not predict future results; real trading adds slippage, taxes "
    "and market impact beyond the modeled costs."
)


class BacktestRequest(BaseModel):
    ticker: str
    strategy: StrategyName = "sma_cross"
    period: Period = "5y"
    market: MarketCode | None = None
    cost_bps: float | None = Field(None, ge=0, le=500, description="Round-trip cost; default from the market")
    execution_lag: int = Field(
        1, ge=1, le=5, description="Sessions between signal and the first return earned"
    )
    model_version: str | None = Field(
        None, description="ml_signal and ppo_sizing only; default: promoted, else latest"
    )


class StrategyOut(BaseModel):
    name: str
    description: str
    needs_model: bool


class MetricsOut(BaseModel):
    days: int
    total_return: float
    cagr: float
    volatility: float
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    max_drawdown_days: int
    calmar: float | None
    hit_rate: float
    exposure: float
    turnover: float
    trades: int
    cost_drag: float


class TradeOut(BaseModel):
    entry_date: date
    exit_date: date | None
    entry_price: float
    exit_price: float
    return_pct: float
    days_held: int


class BacktestResponse(BaseModel):
    ticker: str
    symbol: str
    market: str
    currency: str
    currency_symbol: str
    strategy: StrategyName
    description: str
    period: Period
    start: date
    end: date
    cost_bps: float
    execution_lag: int
    risk_free: float
    metrics: MetricsOut
    buy_and_hold: MetricsOut
    benchmark: MetricsOut | None
    benchmark_symbol: str | None
    dates: list[date]
    equity: dict[str, list[float | None]]  # strategy / buy_and_hold / benchmark, starting at 1.0
    drawdown: dict[str, list[float | None]]
    position: list[float]
    trades: list[TradeOut]
    warnings: list[str]
    disclaimer: str = BACKTEST_DISCLAIMER
