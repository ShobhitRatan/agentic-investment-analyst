import math

import numpy as np
import pandas as pd
import pytest

from app.models.labels import forward_log_return, signal_labels
from app.models.validation import walk_forward_splits


def test_forward_log_return() -> None:
    close = pd.Series([100.0, 110.0, 121.0])
    out = forward_log_return(close, 1)
    assert out.iloc[0] == pytest.approx(math.log(1.1))
    assert out.iloc[1] == pytest.approx(math.log(1.1))
    assert np.isnan(out.iloc[2])  # unknown future: NaN, never filled


def test_signal_labels_use_vol_scaled_threshold() -> None:
    close = pd.Series([100.0, 110.0, 100.0, 100.0, 101.0])
    vol = pd.Series(0.5, index=close.index)  # threshold = 0.5 * 0.5 * sqrt(1/252) = 1.57%
    labels = signal_labels(close, vol, horizon=1, vol_multiple=0.5)
    # +9.5% -> buy, -9.5% -> sell, 0% -> hold, +1% (below 1.57%) -> hold, last unknown
    assert labels.iloc[:4].tolist() == [2.0, 0.0, 1.0, 1.0]
    assert np.isnan(labels.iloc[4])


def test_signal_labels_nan_when_vol_unknown() -> None:
    close = pd.Series([100.0, 120.0, 130.0])
    vol = pd.Series([np.nan, 0.3, 0.3])
    assert np.isnan(signal_labels(close, vol, 1).iloc[0])


def test_walk_forward_is_purged_and_ordered() -> None:
    dates = pd.bdate_range("2015-01-01", periods=1000)
    horizon = 21
    folds = walk_forward_splits(dates, n_splits=5, horizon=horizon)
    assert len(folds) == 5
    for fold in folds:
        first_test = dates.get_loc(fold.test_dates[0])
        last_train = dates.get_loc(fold.train_dates[-1])
        # the last training label (last_train + horizon) ends before the test block starts
        assert last_train + horizon < first_test
        assert fold.train_dates[0] == dates[0]  # expanding window
    tests = [f.test_dates for f in folds]
    for a, b in zip(tests, tests[1:], strict=False):
        assert a[-1] < b[0]  # contiguous, non-overlapping, in time order
    assert tests[-1][-1] == dates[-1]


def test_walk_forward_skips_folds_with_too_little_training() -> None:
    dates = pd.bdate_range("2020-01-01", periods=400)
    folds = walk_forward_splits(dates, n_splits=4, horizon=21, min_train=252)
    assert all(len(f.train_dates) >= 252 for f in folds)
    assert len(folds) < 4
