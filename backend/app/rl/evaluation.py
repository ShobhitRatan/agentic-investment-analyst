"""Out-of-sample comparison of sizing strategies, and the gate for using the PPO policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from app.backtest.engine import run_backtest
from app.backtest.metrics import compute_metrics
from app.backtest.service import PPO
from app.backtest.strategies import vol_target
from app.data.markets import MarketProfile

BASELINES = ("buy_and_hold", "vol_target")
MIN_SEED_SHARE = 0.8


def portfolio_returns(
    positions: pd.Series, frames: Mapping[str, pd.DataFrame], profile: MarketProfile
) -> pd.DataFrame:
    """Net daily return, position and cost, equal-weighted; idle cash earns the risk-free rate."""
    parts = []
    for symbol, target in positions.groupby(level="ticker"):
        target = target.droplevel("ticker")
        close = frames[str(symbol)]["close"].loc[target.index[0] : target.index[-1]]
        r = run_backtest(close, target, profile.round_trip_cost_bps)
        cash = (1 - r.position) * profile.risk_free_fallback / 252
        parts.append(pd.DataFrame({"net": r.returns + cash, "position": r.position, "cost": r.costs}))
    combined = pd.concat(parts)
    return combined.groupby(level=0).mean()


def sharpe(daily: pd.DataFrame, profile: MarketProfile) -> float:
    return compute_metrics(daily["net"], risk_free=profile.risk_free_fallback).sharpe or 0.0


def _summary(daily: pd.DataFrame, periods: Sequence[pd.DatetimeIndex], risk_free: float) -> dict[str, Any]:
    m = compute_metrics(daily["net"], daily["position"], daily["cost"], risk_free)
    by_period = []
    for p in periods:
        part = daily["net"].loc[p[0] : p[-1]]
        by_period.append(compute_metrics(part, risk_free=risk_free).sharpe or 0.0)
    return {
        "sharpe": m.sharpe or 0.0,
        "cagr": m.cagr,
        "volatility": m.volatility,
        "max_drawdown": m.max_drawdown,
        "exposure": m.exposure,
        "turnover": m.turnover,
        "sharpe_by_period": by_period,
    }


def compare(
    ensemble: pd.Series,
    members: pd.DataFrame,
    frames: Mapping[str, pd.DataFrame],
    periods: Sequence[pd.DatetimeIndex],
    profile: MarketProfile,
) -> dict[str, Any]:
    """`ensemble` and `members` are out-of-sample target positions indexed by (ticker, date)."""
    rule = pd.concat({s: vol_target(frames[s]) for s in frames}, names=["ticker", "date"])
    candidates = {
        PPO: ensemble,
        "buy_and_hold": pd.Series(1.0, index=ensemble.index),
        "vol_target": rule.reindex(ensemble.index).fillna(0.0),
    }
    rf = profile.risk_free_fallback
    strategies = {
        name: _summary(portfolio_returns(pos, frames, profile), periods, rf)
        for name, pos in candidates.items()
    }
    seeds = [
        _summary(portfolio_returns(members[c], frames, profile), periods, rf)["sharpe"]
        for c in members.columns
    ]
    return {
        "test_start": str(periods[0][0].date()),
        "test_end": str(periods[-1][-1].date()),
        "cost_bps": profile.round_trip_cost_bps,
        "strategies": strategies,
        "seed_sharpes": seeds,
    }


def ppo_gate(metrics: dict[str, Any]) -> tuple[bool, str]:
    """PPO must beat both baselines overall, in most test years, and with nearly every seed."""
    s = metrics["strategies"]
    ppo = s[PPO]
    for name in BASELINES:
        if ppo["sharpe"] <= s[name]["sharpe"]:
            return False, f"Sharpe {ppo['sharpe']:.2f} does not beat {name} {s[name]['sharpe']:.2f}"
        wins = int(np.sum(np.array(ppo["sharpe_by_period"]) > np.array(s[name]["sharpe_by_period"])))
        if wins * 2 <= len(ppo["sharpe_by_period"]):
            return False, f"beats {name} in only {wins} of {len(ppo['sharpe_by_period'])} test years"
    best = max(s[name]["sharpe"] for name in BASELINES)
    share = float(np.mean([x > best for x in metrics["seed_sharpes"]]))
    if share < MIN_SEED_SHARE:
        return False, f"only {share:.0%} of random seeds beat the best baseline (need {MIN_SEED_SHARE:.0%})"
    return True, "passed"
