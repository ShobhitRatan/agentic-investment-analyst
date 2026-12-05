"""Volatility estimators checked against hand-computed and simulated values."""

import math

import numpy as np
import pandas as pd
import pytest

from app.features import volatility as vol

from .conftest import cleaned_fixture

ANNUAL = math.sqrt(252)


def gbm(n: int, sigma: float, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(0, sigma / ANNUAL, n)
    return pd.Series(100 * np.exp(np.cumsum(r)))


def test_constant_growth_has_zero_vol() -> None:
    close = pd.Series(100 * np.exp(0.01 * np.arange(40)))
    assert vol.close_to_close_vol(close, 20).iloc[-1] == pytest.approx(0, abs=1e-12)


def test_close_to_close_recovers_simulated_sigma() -> None:
    close = gbm(3000, sigma=0.20)
    assert vol.close_to_close_vol(close, 2500).iloc[-1] == pytest.approx(0.20, abs=0.01)
    assert vol.ewma_vol(close).iloc[-1] == pytest.approx(0.20, abs=0.06)


def test_parkinson_hand_computed() -> None:
    # ln(H/L) = 0.02 every day -> sqrt(0.0004 / (4 ln 2)) * sqrt(252)
    low = pd.Series([100.0] * 25)
    high = low * math.exp(0.02)
    expected = math.sqrt(0.0004 / (4 * math.log(2))) * ANNUAL
    assert expected == pytest.approx(0.19067, abs=1e-5)
    assert vol.parkinson_vol(high, low, 20).iloc[-1] == pytest.approx(expected)


def test_garman_klass_hand_computed() -> None:
    # open == close removes the second term: sqrt(0.5 * 0.0004) * sqrt(252)
    low = pd.Series([100.0] * 25)
    high = low * math.exp(0.02)
    mid = low * math.exp(0.01)
    result = vol.garman_klass_vol(mid, high, low, mid, 20).iloc[-1]
    assert result == pytest.approx(math.sqrt(0.0002) * ANNUAL)
    assert result == pytest.approx(0.22450, abs=1e-5)


def test_downside_vol_hand_computed() -> None:
    # log returns alternate +r / -r; downside mean square = r^2 / 2
    r = 0.01
    close = pd.Series(100 * np.exp(np.cumsum([0.0] + [r, -r] * 15)))
    expected = math.sqrt(r**2 / 2) * ANNUAL
    assert vol.downside_vol(close, 20).iloc[-1] == pytest.approx(expected)


def test_rolling_percentile() -> None:
    rising = pd.Series(np.arange(100, dtype=float))
    assert vol.rolling_percentile(rising, 50, 50).iloc[-1] == 1.0
    falling = rising[::-1].reset_index(drop=True)
    assert vol.rolling_percentile(falling, 50, 50).iloc[-1] == pytest.approx(1 / 50)
    assert vol.rolling_percentile(rising, 50, 50).iloc[:49].isna().all()


def test_regime_buckets() -> None:
    pct = pd.Series([0.1, 0.25, 0.5, 0.8, 0.97, np.nan])
    assert vol.vol_regime(pct).tolist() == ["low", "low", "normal", "high", "crisis", pd.NA]


def test_cone_is_ordered_and_current_is_latest() -> None:
    close = gbm(600, sigma=0.3)
    cone = vol.volatility_cone(close)
    assert [r.window for r in cone] == [10, 20, 60, 120, 252]
    for row in cone:
        assert row.min <= row.p25 <= row.median <= row.p75 <= row.max
        assert row.min <= row.current <= row.max
    assert cone[1].current == pytest.approx(vol.close_to_close_vol(close, 20).iloc[-1])


def test_cone_skips_windows_without_enough_history() -> None:
    assert [r.window for r in vol.volatility_cone(gbm(50, 0.2))] == [10, 20]


def test_add_volatility_features_on_real_data() -> None:
    out = vol.add_volatility_features(cleaned_fixture("AAPL"))
    last = out.iloc[-1]
    for col in ["hv_20", "hv_60", "parkinson_20", "garman_klass_20", "ewma_vol"]:
        assert 0.03 < last[col] < 2.0, col  # plausible annualized vol for a large-cap
    assert 0 < last["hv_20_pct_1y"] <= 1
    assert last["vol_regime"] in {"low", "normal", "high", "crisis"}
