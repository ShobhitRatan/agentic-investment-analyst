"""A trained portfolio agent as plain NumPy arrays: loads and runs without PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.allocator.panel import ACTIONS, RISKS, observe
from app.rl.policy import Layers, forward

CLIP = 5.0


@dataclass(frozen=True)
class StateScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, state: np.ndarray) -> StateScaler:
        std = np.nanstd(state, axis=0)
        return cls(np.nanmean(state, axis=0), np.where(std > 1e-12, std, 1.0))

    def transform(self, state: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.nan_to_num(np.clip((state - self.mean) / self.std, -CLIP, CLIP), nan=0.0)
        return out


@dataclass(frozen=True)
class AllocatorPolicy:
    """Networks trained with different seeds; the action is their average."""

    networks: list[Layers]
    scaler: StateScaler

    def act(self, state: np.ndarray, risk: str, previous: np.ndarray | None = None) -> np.ndarray:
        """Action for one day's market state (app.allocator.panel.MARKET_STATE)."""
        before = np.zeros(ACTIONS) if previous is None else previous
        obs = observe(self.scaler.transform(state[None, :]), [RISKS.index(risk)], before[None, :])
        actions = [np.clip(forward(net, obs)[0], -1, 1) for net in self.networks]
        out: np.ndarray = np.mean(actions, axis=0)
        return out
