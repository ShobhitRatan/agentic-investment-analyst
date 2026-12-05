"""Vectorized daily backtest engine.

Timing (the part most backtests get wrong):
  * A strategy returns a *target position* for each date t, using data up to the close of t.
  * That position starts earning from the next session's return: position.shift(lag) with
    lag = 1 (trade at the close of t, the most common convention). lag = 2 is a more
    conservative "trade the next day" assumption.
  * Each change in position pays half the round-trip cost per unit traded, so a full
    entry + exit costs exactly the market's round-trip cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.backtest.metrics import PerformanceMetrics, compute_metrics, drawdown, equity_curve


@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp | None  # None: still open at the end of the test
    entry_price: float
    exit_price: float
    return_pct: float  # net of costs, for the time the position was held
    days_held: int


@dataclass
class BacktestResult:
    returns: pd.Series  # net daily strategy returns
    position: pd.Series  # position held each day (after the execution lag)
    costs: pd.Series  # daily cost paid (as a return)
    equity: pd.Series
    drawdown: pd.Series
    metrics: PerformanceMetrics
    trades: list[Trade]


def run_backtest(
    close: pd.Series,
    target_position: pd.Series,
    round_trip_cost_bps: float,
    risk_free: float = 0.0,
    lag: int = 1,
    allow_short: bool = False,
) -> BacktestResult:
    if lag < 1:
        raise ValueError("lag must be >= 1: a signal computed at the close of t cannot earn t's return")
    target = target_position.reindex(close.index).astype(float).fillna(0.0)
    target = target.clip(-1.0 if allow_short else 0.0, 1.0)

    held = target.shift(lag).fillna(0.0)
    asset_ret = close.pct_change().fillna(0.0)
    traded = held.diff().abs().fillna(held.abs())
    costs = traded * (round_trip_cost_bps / 2) / 1e4
    net = held * asset_ret - costs

    eq = equity_curve(net)
    return BacktestResult(
        returns=net,
        position=held,
        costs=costs,
        equity=eq,
        drawdown=drawdown(eq),
        metrics=compute_metrics(net, held, costs, risk_free),
        trades=extract_trades(close, held, net, costs),
    )


def extract_trades(close: pd.Series, held: pd.Series, net: pd.Series, costs: pd.Series) -> list[Trade]:
    """Contiguous stretches of non-zero position, each counted as one trade.

    A trade's return includes its entry cost (charged on the first held day) and its exit
    cost (charged on the first flat day after it).
    """
    trades: list[Trade] = []
    in_pos = held.abs() > 0
    start: int | None = None
    flags = in_pos.to_numpy()
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(flags) - 1):
            end = i if flag else i - 1  # last day the position was held
            closed = not flag
            growth = float(np.prod(1 + net.to_numpy()[start : end + 1]))
            if closed:
                growth *= 1 - float(costs.iloc[end + 1])
            # entry at the close before the first held day
            entry_idx = max(start - 1, 0)
            trades.append(
                Trade(
                    entry_date=close.index[entry_idx],
                    exit_date=close.index[end] if closed else None,
                    entry_price=float(close.iloc[entry_idx]),
                    exit_price=float(close.iloc[end]),
                    return_pct=growth - 1,
                    days_held=end - start + 1,
                )
            )
            start = None
    return trades
