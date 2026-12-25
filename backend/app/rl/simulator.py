"""Many one-stock trading accounts stepped together (NumPy only).

Timing and costs match app.backtest.engine: the position chosen at the close of day t earns the
return from t to t+1, and each change pays half the round-trip cost per unit traded. Idle cash
earns the risk-free rate, so rewards are returns in excess of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POSITIONS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
ACCOUNT_FEATURES = 2  # current position, drawdown


@dataclass(frozen=True)
class Economics:
    round_trip_cost_bps: float
    risk_free: float
    risk_aversion: float = 3.0  # penalty per unit of variance: 0.5 * risk_aversion * r^2
    reward_scale: float = 100.0


class Accounts:
    """State of `n` accounts: position held and drawdown so far."""

    def __init__(self, n: int, econ: Economics) -> None:
        self.econ = econ
        self.position = np.zeros(n)
        self.equity = np.ones(n)
        self.peak = np.ones(n)

    def reset(self, which: np.ndarray) -> None:
        self.position[which] = 0.0
        self.equity[which] = 1.0
        self.peak[which] = 1.0

    def observe(self, features: np.ndarray) -> np.ndarray:
        drawdown = self.equity / self.peak - 1
        account = np.column_stack([self.position, 5 * drawdown])
        return np.concatenate([features, account], axis=1).astype(np.float32)

    def step(self, target: np.ndarray, next_return: np.ndarray) -> np.ndarray:
        """Move to `target`, earn the next return, and get the risk-adjusted reward."""
        cost = np.abs(target - self.position) * self.econ.round_trip_cost_bps / 2 / 1e4
        excess = target * (next_return - self.econ.risk_free / 252) - cost
        self.position = target.astype(float)
        self.equity *= 1 + excess + self.econ.risk_free / 252
        self.peak = np.maximum(self.peak, self.equity)
        reward: np.ndarray = self.econ.reward_scale * (excess - 0.5 * self.econ.risk_aversion * excess**2)
        return reward
