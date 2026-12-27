"""Pre-picked portfolio for a risk setting."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.analysis import RiskProfile
from app.schemas.screen import ScreenBrief

PORTFOLIO_DISCLAIMER = (
    "Automated research for education only, not investment advice. The backtest uses companies that are "
    "in the index today, so it leaves out ones that failed and looks better than an investor would have done."
)


class Holding(BaseModel):
    symbol: str
    name: str | None  # company name
    sector: str | None
    weight: float  # share of the portfolio
    close: float
    momentum: float | None  # return over 12 months, leaving out the latest month
    volatility: float  # yearly
    rank: int | None  # place in the ranking; None for a stock outside the saved candidates
    funds: int | None  # followed US funds that report holding it; None for Indian stocks
    added: bool  # chosen by the user, not by the ranking
    screen: ScreenBrief | None = None  # business quality; does not affect the picks


class PeriodResult(BaseModel):
    cagr: float
    sharpe: float | None
    volatility: float
    max_drawdown: float


class PortfolioSeries(BaseModel):
    key: str  # portfolio | equal_weight | index
    label: str
    equity: list[float]
    unseen: PeriodResult  # period that played no part in choosing the rule
    earlier: PeriodResult


class PortfolioBacktest(BaseModel):
    start: date
    split: date  # first day of the unseen period
    end: date
    dates: list[date]  # of `equity`, unseen period only
    series: list[PortfolioSeries]


class PortfolioOut(BaseModel):
    market: str
    risk_profile: RiskProfile
    currency_symbol: str
    as_of: date | None  # trading day the ranking is based on; None before the first ranking
    ranked_from: int = 0
    method: Literal["rules", "agent"] = "rules"  # agent: the learning agent, once it passed its test
    holdings: list[Holding] = Field(default_factory=list)
    cash: float = 1.0
    expected_volatility: float = 0.0
    target_volatility: float
    max_position: float
    problems: dict[str, str] = Field(default_factory=dict)  # added symbol -> why it is missing
    backtest: PortfolioBacktest | None = None
    disclaimer: str = PORTFOLIO_DISCLAIMER
