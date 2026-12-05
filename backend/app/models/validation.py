"""Walk-forward validation with purging.

Expanding training window, contiguous test blocks at the end of history. A training row
at date i has a label that looks h sessions ahead, so it is only allowed if i + h falls
before the first test date ("purge"). Without this, overlapping labels leak test-period
returns into training and inflate every metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


def walk_forward_splits(
    dates: pd.DatetimeIndex,
    n_splits: int,
    horizon: int,
    test_fraction: float = 0.5,
    min_train: int = 252,
) -> list[Fold]:
    """Split sorted unique dates into expanding-window folds.

    The last `test_fraction` of dates is cut into `n_splits` test blocks. Folds whose
    purged training window would be shorter than `min_train` sessions are skipped.
    """
    dates = pd.DatetimeIndex(dates).unique().sort_values()
    n = len(dates)
    test_size = int(n * test_fraction) // n_splits
    if test_size < 1:
        return []
    folds = []
    for k in range(n_splits):
        start = n - (n_splits - k) * test_size
        end = start + test_size if k < n_splits - 1 else n
        train_end = start - horizon
        if train_end < min_train:
            continue
        folds.append(Fold(train_dates=dates[:train_end], test_dates=dates[start:end]))
    return folds
