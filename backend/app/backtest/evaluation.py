"""Backtest the ML signal on its out-of-sample walk-forward predictions, per ticker."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from app.backtest.engine import run_backtest
from app.backtest.strategies import ml_signal_positions
from app.data.markets import MarketProfile


def ticker_predictions(oos: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Rows of a (date, ticker) prediction frame for one ticker, indexed by date."""
    part = pd.DataFrame(oos.xs(ticker, level="ticker"))
    part.index = pd.DatetimeIndex(part.index)
    return part.sort_index()


def evaluate_ml_backtest(
    oos: pd.DataFrame,
    frames: Mapping[str, pd.DataFrame],
    profile: MarketProfile,
) -> dict[str, Any]:
    """Net-of-cost Sharpe of the ML strategy vs. buy-and-hold over the same OOS dates."""
    per_ticker: dict[str, dict[str, float | None]] = {}
    tickers = oos.index.get_level_values("ticker").unique()
    for t in tickers:
        if t not in frames:
            continue
        probs = ticker_predictions(oos, t)
        close = frames[t]["close"].loc[probs.index[0] : probs.index[-1]]
        if len(close) < 60:
            continue
        cost, rf = profile.round_trip_cost_bps, profile.risk_free_fallback
        ml = run_backtest(close, ml_signal_positions(probs), cost, risk_free=rf).metrics
        bh = run_backtest(close, pd.Series(1.0, index=close.index), cost, risk_free=rf).metrics
        per_ticker[str(t)] = {
            "ml_sharpe": ml.sharpe,
            "bh_sharpe": bh.sharpe,
            "ml_cagr": ml.cagr,
            "bh_cagr": bh.cagr,
            "ml_max_drawdown": ml.max_drawdown,
            "bh_max_drawdown": bh.max_drawdown,
            "ml_exposure": ml.exposure,
            "ml_turnover": ml.turnover,
        }
    scored = [v for v in per_ticker.values() if v["ml_sharpe"] is not None and v["bh_sharpe"] is not None]
    if not scored:
        return {"tickers": 0, "per_ticker": per_ticker}

    def mean(key: str) -> float:
        return float(np.mean([float(v[key]) for v in scored]))  # type: ignore[arg-type]

    return {
        "tickers": len(scored),
        "cost_bps": profile.round_trip_cost_bps,
        "ml_sharpe_mean": mean("ml_sharpe"),
        "bh_sharpe_mean": mean("bh_sharpe"),
        "ml_cagr_mean": mean("ml_cagr"),
        "bh_cagr_mean": mean("bh_cagr"),
        "share_beating_bh": float(np.mean([float(v["ml_sharpe"]) > float(v["bh_sharpe"]) for v in scored])),  # type: ignore[arg-type]
        "per_ticker": per_ticker,
    }
