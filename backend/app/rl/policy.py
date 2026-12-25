"""A trained sizing policy as plain NumPy arrays: loads and runs without PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.rl.data import MARKET_FEATURES, Scaler
from app.rl.simulator import POSITIONS, Accounts, Economics

Layers = list[tuple[np.ndarray, np.ndarray]]  # (weights, bias) per linear layer, tanh between


def forward(layers: Layers, obs: np.ndarray) -> np.ndarray:
    x = obs
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = np.tanh(x)
    return x


@dataclass
class SizingPolicy:
    """Networks trained with different seeds; the target position is their average."""

    networks: list[Layers]
    scaler: Scaler
    econ: Economics

    def member_positions(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Target position per row (index ticker, date) for each network, starting from cash."""
        groups = [g for _, g in rows.groupby(level="ticker", sort=False)]
        days = max(len(g) for g in groups)
        features = np.zeros((len(groups), days, len(MARKET_FEATURES)), dtype=np.float32)
        returns = np.zeros((len(groups), days))
        for i, g in enumerate(groups):  # shorter histories are padded at the end and cut off below
            features[i, : len(g)] = self.scaler.transform(g)
            returns[i, : len(g)] = g["next_return"].fillna(0.0)
        targets = np.empty((len(groups), days, len(self.networks)))
        for n, net in enumerate(self.networks):
            accounts = Accounts(len(groups), self.econ)
            for t in range(days):
                action = np.argmax(forward(net, accounts.observe(features[:, t])), axis=1)
                targets[:, t, n] = POSITIONS[action]
                accounts.step(targets[:, t, n], returns[:, t])
        return pd.concat([pd.DataFrame(targets[i, : len(g)], index=g.index) for i, g in enumerate(groups)])

    def positions(self, rows: pd.DataFrame) -> pd.Series:
        return pd.Series(self.member_positions(rows).mean(axis=1), name="position")
