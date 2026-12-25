"""Rows the sizing agent learns from: what it could know at each close, and the next return.

The volatility-outlook probability is always out of sample: for each date it comes from a model
trained only on earlier dates (purged walk-forward). Using the shipped model here would leak the
future into training and make the backtest worthless.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.models.dataset import model_features
from app.models.validation import walk_forward_splits
from app.models.vol_outlook import HORIZON, MIN_FEATURE_SHARE, build_outlook_data, fit_vol_outlook

MARKET_FEATURES = [
    "p_vol_rise",
    "hv_20",
    "hv_ratio_20_60",
    "hv_20_pct_1y",
    "volidx_level",
    "volidx_pct_1y",
    "dist_sma_200",
    "sma_50_vs_200",
    "mom_21",
    "mom_63",
    "mom_252",
    "rsi_14",
    "beta_60",
    "pct_from_high_252",
]
CLIP = 5.0


def out_of_sample_vol_outlook(
    frames: Mapping[str, pd.DataFrame],
    blocks: int = 8,
    test_fraction: float = 0.8,
    params: dict[str, Any] | None = None,
) -> tuple[pd.Series, list[pd.DatetimeIndex]]:
    """P(volatility rises) per (date, ticker), plus the date blocks each model predicted."""
    data = build_outlook_data(frames)
    dates = data.X.index.get_level_values("date")
    folds = walk_forward_splits(pd.DatetimeIndex(dates.unique()), blocks, HORIZON, test_fraction)
    if not folds:
        raise ValueError("Not enough history for walk-forward volatility predictions")
    # All rows, including the latest ones that have no label yet.
    parts = []
    for symbol, frame in frames.items():
        x = model_features(frame)
        x.index = pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(frame.index), [symbol] * len(frame)], names=["date", "ticker"]
        )
        parts.append(x[x.notna().mean(axis=1) >= MIN_FEATURE_SHARE])
    X = pd.concat(parts).sort_index()
    all_dates = pd.DatetimeIndex(X.index.get_level_values("date"))
    unique = pd.DatetimeIndex(all_dates.unique()).sort_values()
    out, periods = [], []
    for i, fold in enumerate(folds):
        train = dates.isin(fold.train_dates)
        start = fold.test_dates[0]
        end = folds[i + 1].test_dates[0] if i + 1 < len(folds) else None
        period = unique[(unique >= start) & ((unique < end) if end is not None else True)]
        model = fit_vol_outlook(data.X[train], data.y[train], params)
        out.append(model.predict(X[all_dates.isin(period)]))
        periods.append(period)
    return pd.concat(out).sort_index(), periods


def sizing_rows(frames: Mapping[str, pd.DataFrame], p_vol_rise: pd.Series) -> pd.DataFrame:
    """One row per (ticker, date): MARKET_FEATURES and `next_return` (NaN on the latest date)."""
    parts = []
    for symbol in sorted(frames):
        frame = frames[symbol]
        p = p_vol_rise.xs(symbol, level="ticker")
        x = model_features(frame)
        x["p_vol_rise"] = p.reindex(frame.index)
        x["next_return"] = frame["close"].shift(-1) / frame["close"] - 1
        x = x.loc[p.index.min() :, [*MARKET_FEATURES, "next_return"]]
        x.index = pd.MultiIndex.from_arrays(
            [[symbol] * len(x), pd.DatetimeIndex(x.index)], names=["ticker", "date"]
        )
        parts.append(x)
    return pd.concat(parts)


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, rows: pd.DataFrame) -> Scaler:
        values = rows[MARKET_FEATURES].to_numpy(dtype=float)
        std = np.nanstd(values, axis=0)
        return cls(np.nanmean(values, axis=0), np.where(std > 1e-12, std, 1.0))

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        """Standardized features; missing values become 0 (the training average)."""
        z = (rows[MARKET_FEATURES].to_numpy(dtype=float) - self.mean) / self.std
        out: np.ndarray = np.nan_to_num(np.clip(z, -CLIP, CLIP), nan=0.0).astype(np.float32)
        return out
