"""Which trading day is the latest finished one (weekends, holidays and early closes included)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache

import pandas as pd

from app.data.markets import PROFILES, MarketCode

SETTLE = pd.Timedelta(minutes=15)  # closing prices take a few minutes to become final


@lru_cache(maxsize=32)
def _closes(calendar_name: str, day: date) -> pd.Series:
    import pandas_market_calendars as mcal

    schedule = mcal.get_calendar(calendar_name).schedule(day - timedelta(days=14), day + timedelta(days=1))
    closes: pd.Series = schedule["market_close"]
    return closes


def last_closed_session(market: MarketCode, now: datetime) -> date:
    """The latest trading day whose close is in the past, so a half-finished bar is never used."""
    closes = _closes(PROFILES[market].calendar, now.date())
    last: date = pd.Timestamp(closes.index[closes + SETTLE <= pd.Timestamp(now)][-1]).date()
    return last
