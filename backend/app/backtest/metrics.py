"""Performance metrics for a daily return series."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class PerformanceMetrics:
    days: int
    total_return: float
    cagr: float
    volatility: float  # annualized
    sharpe: float | None  # annualized, excess over the risk-free rate; None if no volatility
    sortino: float | None
    max_drawdown: float  # negative, e.g. -0.25 = 25% peak-to-trough
    max_drawdown_days: int  # longest stretch below a previous peak, in sessions
    calmar: float | None  # CAGR / |max drawdown|
    hit_rate: float  # share of invested days with a positive return
    exposure: float  # average |position|
    turnover: float  # annualized sum of |position changes| (2.0 = one round trip a year)
    trades: int  # number of entries into a position
    cost_drag: float  # total return lost to transaction costs (sum of daily costs)

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns.fillna(0.0)).cumprod()


def drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def _longest_underwater(dd: pd.Series) -> int:
    longest = current = 0
    for below in (dd < 0).to_numpy():
        current = current + 1 if below else 0
        longest = max(longest, current)
    return longest


def compute_metrics(
    returns: pd.Series,
    position: pd.Series | None = None,
    costs: pd.Series | None = None,
    risk_free: float = 0.0,
) -> PerformanceMetrics:
    """`returns` are net daily simple returns; `position` the position held each day."""
    r = returns.fillna(0.0)
    n = len(r)
    eq = equity_curve(r)
    total = float(eq.iloc[-1] - 1) if n else 0.0
    years = n / TRADING_DAYS
    cagr = float(eq.iloc[-1] ** (1 / years) - 1) if n and eq.iloc[-1] > 0 else -1.0

    vol = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS)) if n > 1 else 0.0
    excess = r - risk_free / TRADING_DAYS
    sharpe = float(excess.mean() / r.std(ddof=1) * math.sqrt(TRADING_DAYS)) if vol > 1e-12 else None
    downside = float(np.sqrt(np.mean(np.minimum(excess.to_numpy(), 0.0) ** 2)))
    sortino = float(excess.mean() / downside * math.sqrt(TRADING_DAYS)) if downside > 1e-12 else None

    dd = drawdown(eq)
    max_dd = float(dd.min()) if n else 0.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else None

    pos = position.fillna(0.0) if position is not None else pd.Series(1.0, index=r.index)
    invested = pos.abs() > 0
    hit = float((r[invested] > 0).mean()) if invested.any() else 0.0
    changes = pos.diff().abs().fillna(pos.abs())
    turnover = float(changes.sum() / years) if years > 0 else 0.0
    entries = int(((pos.abs() > 0) & (pos.shift(1, fill_value=0.0).abs() == 0)).sum())

    return PerformanceMetrics(
        days=n,
        total_return=total,
        cagr=cagr,
        volatility=vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        max_drawdown_days=_longest_underwater(dd),
        calmar=calmar,
        hit_rate=hit,
        exposure=float(pos.abs().mean()) if n else 0.0,
        turnover=turnover,
        trades=entries,
        cost_drag=float(costs.sum()) if costs is not None else 0.0,
    )
