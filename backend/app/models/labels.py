"""Training targets. These are the ONLY place future data is used, and only as labels.

Labels use shift(-h): the label at date t describes what happens after t. The last h rows
have no label (NaN) and are dropped from training, never filled.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.features.volatility import TRADING_DAYS

CLASSES = ("sell", "hold", "buy")  # class index 0, 1, 2
GROWTH_HORIZONS = (21, 63, 252)  # ~1M, 3M, 12M


def forward_log_return(close: pd.Series, horizon: int) -> pd.Series:
    return pd.Series(np.log(close.shift(-horizon) / close), index=close.index)


def signal_labels(
    close: pd.Series, daily_vol: pd.Series, horizon: int, vol_multiple: float = 0.5
) -> pd.Series:
    """0 = sell, 1 = hold, 2 = buy.

    The threshold scales with the stock's own volatility so a 5% move counts as large for a
    utility but not for a small-cap: threshold = vol_multiple * annual_vol * sqrt(h / 252).
    `daily_vol` is annualized volatility known at t (e.g. hv_20).
    """
    fwd = forward_log_return(close, horizon)
    threshold = vol_multiple * daily_vol * math.sqrt(horizon / TRADING_DAYS)
    label = pd.Series(1.0, index=close.index)
    label[fwd > threshold] = 2.0
    label[fwd < -threshold] = 0.0
    label[fwd.isna() | threshold.isna()] = np.nan
    return label
