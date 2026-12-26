"""One train/score period of the PPO search, stored as plain arrays.

The arrays are memory-mapped, so any number of worker processes share one copy. Scoring gives the
same Sharpe ratio as app.rl.evaluation (tested) but takes a fraction of the time.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.rl.data import MARKET_FEATURES, Scaler
from app.rl.policy import Layers, forward
from app.rl.simulator import POSITIONS, Accounts, Economics
from app.rl.train import training_rows

ARRAYS = ("features", "returns", "sizes", "test_features", "test_returns", "test_held")


@dataclass
class Fold:
    econ: Economics
    features: np.ndarray  # training rows, all stocks one after the other
    returns: np.ndarray
    sizes: np.ndarray  # training rows per stock
    test_features: np.ndarray  # (stock, day, feature); zeros where a stock has no data
    test_returns: np.ndarray  # (stock, day): return from this close to the stock's next one
    test_held: np.ndarray  # (stock, day): True where the stock has data

    @classmethod
    def build(cls, rows: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, econ: Economics) -> Fold:
        """Train on what is known before `start`; score on [start, end)."""
        train = training_rows(rows, start)
        train = train[train["next_return"].notna()]
        scaler = Scaler.fit(train)
        dates = pd.DatetimeIndex(rows.index.get_level_values("date"))
        test = rows[(dates >= start) & (dates < end)]
        days = pd.DatetimeIndex(test.index.get_level_values("date")).unique().sort_values()
        groups = [g.droplevel("ticker") for _, g in test.groupby(level="ticker", sort=False)]
        shape = (len(groups), len(days))
        features = np.zeros((*shape, len(MARKET_FEATURES)), dtype=np.float32)
        returns, held = np.zeros(shape), np.zeros(shape, dtype=bool)
        for i, g in enumerate(groups):
            at = days.get_indexer(pd.DatetimeIndex(g.index))
            features[i, at] = scaler.transform(g)
            returns[i, at] = g["next_return"].fillna(0.0)
            held[i, at] = True
        sizes = train.groupby(level="ticker", sort=False).size().to_numpy()
        return cls(econ, scaler.transform(train), train["next_return"].to_numpy(dtype=float), sizes,
                   features, returns, held)  # fmt: skip

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name in ARRAYS:
            np.save(folder / f"{name}.npy", getattr(self, name))
        (folder / "econ.pkl").write_bytes(pickle.dumps(self.econ))

    @classmethod
    def load(cls, folder: Path) -> Fold:
        # np.asarray drops the slow memmap class but still reads from the shared file.
        arrays = [np.asarray(np.load(folder / f"{name}.npy", mmap_mode="r")) for name in ARRAYS]
        return cls(pickle.loads((folder / "econ.pkl").read_bytes()), *arrays)

    def score(self, network: Layers) -> tuple[float, float]:
        """(Sharpe ratio, average share invested) of an equal-weighted portfolio, after costs."""
        accounts = Accounts(len(self.test_returns), self.econ)
        days = self.test_returns.shape[1]
        net, share = np.zeros(days), np.zeros(days)
        cost = self.econ.round_trip_cost_bps / 2 / 1e4
        cash = self.econ.risk_free / 252
        earned = np.zeros(len(self.test_returns))  # what each stock's account makes the next day it trades
        invested = np.zeros(len(self.test_returns))
        started = np.zeros(len(self.test_returns), dtype=bool)
        for t in range(days):
            here = self.test_held[:, t]
            net[t] = np.where(started, earned, cash)[here].mean()
            share[t] = invested[here].mean()
            action = np.argmax(forward(network, accounts.observe(self.test_features[:, t])), axis=1)
            target = np.where(here, POSITIONS[action], accounts.position)
            traded = np.abs(target - accounts.position)
            today = target * self.test_returns[:, t] - traded * cost + (1 - target) * cash
            earned, invested = np.where(here, today, earned), np.where(here, target, invested)
            before = accounts.equity.copy(), accounts.peak.copy()
            accounts.step(target, self.test_returns[:, t])
            for now, old in zip((accounts.equity, accounts.peak), before, strict=True):
                now[~here] = old[~here]
            started |= here
        spread = net.std(ddof=1) * np.sqrt(252)
        sharpe = float((net - cash).mean() * 252 / spread) if spread > 1e-12 else 0.0
        return sharpe, float(share.mean())
