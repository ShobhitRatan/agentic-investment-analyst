"""Strategies: feature frame -> target position per date (0 = flat, 1 = fully long).

Rules for every strategy:
  * the position at date t may use only data up to the close of t (tests enforce this);
  * parameters are fixed in advance (textbook values), never tuned on the test period.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.models.labels import CLASSES

StrategyFn = Callable[[pd.DataFrame], pd.Series]


def buy_and_hold(f: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=f.index)


def sma_cross(f: pd.DataFrame) -> pd.Series:
    """Long while the 50-day average is above the 200-day average ("golden cross")."""
    return (f["sma_50"] > f["sma_200"]).astype(float)


def momentum_12_1(f: pd.DataFrame) -> pd.Series:
    """Long when the 12-month return, skipping the latest month, is positive."""
    close = f["close"]
    mom = close.shift(21) / close.shift(252) - 1
    return (mom > 0).astype(float)


def rsi_reversion(f: pd.DataFrame, entry: float = 30.0, exit_: float = 55.0) -> pd.Series:
    """Buy oversold (RSI < 30), sell once it recovers (RSI > 55)."""
    rsi = f["rsi_14"].to_numpy()
    pos = np.zeros(len(rsi))
    holding = False
    for i, value in enumerate(rsi):
        if np.isnan(value):
            holding = False
        elif not holding and value < entry:
            holding = True
        elif holding and value > exit_:
            holding = False
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=f.index)


def trend_vol_filter(f: pd.DataFrame) -> pd.Series:
    """Long above the 200-day average, but step aside in high / crisis volatility regimes."""
    above = f["close"] > f["sma_200"]
    calm = ~f["vol_regime"].isin(["high", "crisis"]).fillna(False).astype(bool)
    return (above & calm).astype(float)


def vol_target(f: pd.DataFrame, target: float = 0.15) -> pd.Series:
    """Always long, sized so recent volatility matches `target` (capped at 100%)."""
    return (target / f["hv_20"]).clip(upper=1.0).fillna(0.0)


def ml_signal_positions(probs: pd.DataFrame, margin: float = 0.0) -> pd.Series:
    """Long when P(buy) beats both P(hold) and P(sell) by `margin`."""
    p = probs[list(CLASSES)]
    long = (p["buy"] > p["hold"] + margin) & (p["buy"] > p["sell"] + margin)
    return long.astype(float)


@dataclass(frozen=True)
class StrategyInfo:
    name: str
    description: str
    fn: StrategyFn | None  # None: needs saved model output (ml_signal, ppo_sizing)


STRATEGIES: dict[str, StrategyInfo] = {
    s.name: s
    for s in [
        StrategyInfo("buy_and_hold", "Always fully invested (the baseline).", buy_and_hold),
        StrategyInfo("sma_cross", "Long while SMA 50 > SMA 200.", sma_cross),
        StrategyInfo(
            "momentum_12_1",
            "Long when the 12-month return (skipping the last month) is positive.",
            momentum_12_1,
        ),
        StrategyInfo("rsi_reversion", "Buy when RSI(14) < 30, sell when RSI > 55.", rsi_reversion),
        StrategyInfo(
            "trend_vol_filter",
            "Long above SMA 200 except in high/crisis volatility regimes.",
            trend_vol_filter,
        ),
        StrategyInfo("vol_target", "Always long, position sized to 15% annualized volatility.", vol_target),
        StrategyInfo(
            "ml_signal",
            "Long when the trained model's P(buy) is the highest class. Uses only out-of-sample "
            "walk-forward predictions saved at training time.",
            None,
        ),
        StrategyInfo(
            "ppo_sizing",
            "Experimental reinforcement learning (PPO): holds 0-100% based on the volatility outlook, "
            "trend and momentum. Uses only positions from years the agent never trained on.",
            None,
        ),
    ]
}
