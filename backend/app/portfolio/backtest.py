"""Regularly rebalanced backtest of the portfolio picker."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import pandas as pd

from app.data.markets import MarketProfile
from app.portfolio.picker import MIN_SESSIONS, STOCKS, pick, size, stock_measures

LAG = 1  # decided after the close of t, bought at the close of t+1
Chooser = Callable[[pd.DataFrame, pd.DataFrame], pd.Series]  # closes, returns known by t -> weights


def picker(rule: Callable[[pd.DataFrame], pd.Series], sectors: Mapping[str, str], risk: str) -> Chooser:
    def choose(close: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
        chosen = pick(rule(stock_measures(close)), sectors, STOCKS[risk])
        return size(returns, chosen, risk).stocks

    return choose


def everything(close: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """The benchmark: the same amount of every stock on the list."""
    names = stock_measures(close).index
    return pd.Series(1 / len(names), index=names)


def simulate(
    close: pd.DataFrame, profile: MarketProfile, choose: Chooser, every: Literal["M", "W", "D"] = "M"
) -> pd.Series:
    """Daily net returns, decided on the last session of each month, week or day.

    Weights drift with prices between rebalances; cash earns the risk-free rate.
    """
    returns = close.pct_change(fill_method=None).fillna(0.0)
    days = pd.DatetimeIndex(close.index)
    period_of = pd.Series(days.to_period(every), index=days)
    ends = [
        i for i in range(MIN_SESSIONS - 1, len(days) - LAG - 1) if period_of.iloc[i] != period_of.iloc[i + 1]
    ]
    cash_daily = profile.risk_free_fallback / 252
    one_side = profile.round_trip_cost_bps / 2 / 10_000
    held = pd.Series(dtype=float)
    out: list[pd.Series] = []
    for k, t in enumerate(ends):
        target = choose(close.iloc[: t + 1], returns.iloc[: t + 1])
        start, stop = t + LAG + 1, (ends[k + 1] + LAG + 1 if k + 1 < len(ends) else len(days))
        period = returns.iloc[start:stop][list(target.index)]
        if period.empty:
            break
        growth = (1 + period).cumprod()
        cash = (1 - target.sum()) * pd.Series(
            [(1 + cash_daily) ** (i + 1) for i in range(len(period))], index=period.index
        )
        value = growth.mul(target, axis=1).sum(axis=1) + cash
        daily = value / value.shift(1, fill_value=1.0) - 1
        traded = target.sub(held, fill_value=0.0).abs().sum()
        daily.iloc[0] -= traded * one_side
        held = growth.iloc[-1] * target / value.iloc[-1]
        out.append(daily)
    result: pd.Series = pd.concat(out)
    return result
