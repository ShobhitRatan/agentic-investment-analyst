"""Which trading day is the latest finished one (weekends, holidays and early closes included)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache

import pandas as pd

from app.data.markets import PROFILES, MarketCode

SETTLE = pd.Timedelta(minutes=15)  # closing prices take a few minutes to become final


@lru_cache(maxsize=32)
def _schedule(calendar_name: str, day: date) -> pd.DataFrame:
    import pandas_market_calendars as mcal

    schedule: pd.DataFrame = mcal.get_calendar(calendar_name).schedule(
        day - timedelta(days=14), day + timedelta(days=1)
    )
    return schedule


def _closed(market: MarketCode, now: datetime) -> pd.DatetimeIndex:
    closes = _schedule(PROFILES[market].calendar, now.date())["market_close"]
    return pd.DatetimeIndex(closes.index[closes + SETTLE <= pd.Timestamp(now)])


def last_closed_session(market: MarketCode, now: datetime) -> date:
    """The latest trading day whose close is in the past, so a half-finished bar is never used."""
    last: date = _closed(market, now)[-1].date()
    return last


def session_before_last(market: MarketCode, now: datetime) -> date | None:
    """The trading day before the latest finished one, or None while the market is open.

    A decision for that day earns from the session after the latest finished one. Once that session has
    opened, its outcome is partly known, so the decision may no longer be recorded.
    """
    schedule = _schedule(PROFILES[market].calendar, now.date())
    moment = pd.Timestamp(now)
    if ((schedule["market_open"] <= moment) & (moment < schedule["market_close"] + SETTLE)).any():
        return None
    before: date = _closed(market, now)[-2].date()
    return before
