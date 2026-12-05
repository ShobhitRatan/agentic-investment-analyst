"""Indicator values checked against hand-computed numbers."""

import numpy as np
import pandas as pd
import pytest

from app.features import indicators as ind

from .conftest import cleaned_fixture

NAN = np.nan


def s(*values: float) -> pd.Series:
    return pd.Series(values, dtype=float)


def assert_series(actual: pd.Series, expected: list[float]) -> None:
    np.testing.assert_allclose(actual.to_numpy(), np.array(expected), rtol=1e-6, equal_nan=True)


def test_sma() -> None:
    assert_series(ind.sma(s(1, 2, 3, 4, 5), 3), [NAN, NAN, 2, 3, 4])


def test_ema_seeded_with_first_value() -> None:
    # span 3 -> alpha 0.5: 1, 1.5, 2.25; NaN until 3 observations
    assert_series(ind.ema(s(1, 2, 3), 3), [NAN, NAN, 2.25])


def test_rsi_hand_computed() -> None:
    # deltas: +1, -1, +2; Wilder alpha 0.5
    # gains 1 -> 0.5 -> 1.25, losses 0 -> 0.5 -> 0.25; RS 1 -> 5
    assert_series(ind.rsi(s(1, 2, 1, 3), window=2), [NAN, NAN, 50, 100 - 100 / 6])


@pytest.mark.parametrize(
    ("closes", "expected"),
    [(range(1, 40), 100.0), (range(40, 1, -1), 0.0), ([5.0] * 40, 50.0)],
)
def test_rsi_extremes(closes: range | list[float], expected: float) -> None:
    assert ind.rsi(pd.Series(list(closes), dtype=float)).iloc[-1] == pytest.approx(expected)


def test_macd_hist_is_line_minus_signal() -> None:
    close = pd.Series(np.linspace(100, 130, 60))
    m = ind.macd(close)
    assert list(m.columns) == ["macd", "macd_signal", "macd_hist"]
    valid = m.dropna()
    np.testing.assert_allclose(valid["macd_hist"], valid["macd"] - valid["macd_signal"])
    assert (valid["macd"] > 0).all()  # steady uptrend: fast EMA above slow EMA


def test_bollinger_hand_computed() -> None:
    b = ind.bollinger(s(1, 2, 3), window=3, k=2).iloc[-1]
    sd = np.sqrt(2 / 3)  # population std of 1, 2, 3
    assert b["bb_mid"] == pytest.approx(2)
    assert b["bb_upper"] == pytest.approx(2 + 2 * sd)
    assert b["bb_lower"] == pytest.approx(2 - 2 * sd)
    assert b["bb_pct_b"] == pytest.approx((3 - (2 - 2 * sd)) / (4 * sd))
    assert b["bb_bandwidth"] == pytest.approx(4 * sd / 2)


def test_bollinger_flat_series_has_no_pct_b() -> None:
    b = ind.bollinger(s(*[10.0] * 25)).iloc[-1]
    assert b["bb_upper"] == b["bb_lower"] == 10
    assert np.isnan(b["bb_pct_b"])


def test_true_range_and_atr() -> None:
    high, low, close = s(10, 11, 10.2), s(9, 10, 8), s(9.5, 10.5, 9)
    # bar 2: max(1, |11-9.5|, |10-9.5|) = 1.5; bar 3: max(2.2, 0.3, 2.5) = 2.5
    assert_series(ind.true_range(high, low, close), [1, 1.5, 2.5])
    # Wilder alpha 0.5: 1 -> 1.25 -> 1.875
    assert_series(ind.atr(high, low, close, window=2), [NAN, 1.25, 1.875])


def test_stochastic() -> None:
    st = ind.stochastic(s(10, 11, 12, 13), s(8, 9, 10, 11), s(9, 10, 12, 12), 3, 2)
    assert_series(st["stoch_k"], [NAN, NAN, 100, 75])
    assert_series(st["stoch_d"], [NAN, NAN, NAN, 87.5])


def test_obv() -> None:
    assert_series(ind.obv(s(10, 11, 10, 10), s(100, 200, 300, 400)), [0, 200, -100, -100])


def test_momentum() -> None:
    assert_series(ind.momentum(s(100, 110, 121), 1), [NAN, 0.1, 0.1])


def test_add_indicators_on_real_data() -> None:
    df = cleaned_fixture("RELIANCE.NS")
    out = ind.add_indicators(df)
    expected = {
        "log_return", "sma_20", "sma_50", "sma_200", "ema_12", "ema_26", "dist_sma_50",
        "dist_sma_200", "sma_50_vs_200", "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_mid", "bb_upper", "bb_lower", "bb_pct_b", "bb_bandwidth", "stoch_k", "stoch_d",
        "atr_14", "atr_pct", "mom_21", "mom_63", "mom_126", "mom_252",
        "pct_from_high_252", "pct_from_low_252", "obv", "rel_volume_20",
    }
    assert expected <= set(out.columns)
    assert len(out) == len(df) and "sma_20" not in df  # input not mutated
    last = out.iloc[-1]
    assert 0 <= last["rsi_14"] <= 100
    assert 0 <= last["stoch_k"] <= 100
    assert last["pct_from_high_252"] <= 0 <= last["pct_from_low_252"]
    assert not np.isinf(out.select_dtypes("number").to_numpy()).any()
