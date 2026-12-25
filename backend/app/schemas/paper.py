"""Paper-trading track record."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel

PAPER_DISCLAIMER = (
    "Paper trading only: no real orders are placed. Decisions are recorded before the outcome is "
    "known and are never changed. Short records are mostly luck. Not investment advice."
)


class PaperStrategyOut(BaseModel):
    key: str
    label: str
    equity: list[float | None]  # growth of 1, aligned with `dates`
    drawdown: list[float | None]
    total_return: float
    sharpe: float | None  # None until there are enough sessions
    max_drawdown: float
    exposure: float


class PaperAgentOut(BaseModel):
    version: str
    role: str
    since: date
    note: str


class VolTrackOut(BaseModel):
    recorded: int
    scored: int
    accuracy: float | None
    confident_scored: int  # forecasts made with at least 80% confidence
    confident_accuracy: float | None


class PaperTrackRecord(BaseModel):
    market: str
    first_decision: date | None = None
    last_decision: date | None = None
    last_run: datetime | None = None
    last_run_note: str | None = None
    stocks: int
    dates: list[date]
    strategies: list[PaperStrategyOut]
    agents: list[PaperAgentOut]
    volatility: VolTrackOut
    headlines_saved: int
    headlines_labeled: int
    min_sessions: int  # sessions needed before a Sharpe ratio is shown
    disclaimer: str = PAPER_DISCLAIMER
