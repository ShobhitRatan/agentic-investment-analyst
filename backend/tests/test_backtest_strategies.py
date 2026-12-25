import numpy as np
import pandas as pd
import pytest

from app.backtest import strategies as st
from app.features.service import build_features

from .conftest import cleaned_fixture


def frame(**cols: list[float]) -> pd.DataFrame:
    n = len(next(iter(cols.values())))
    return pd.DataFrame(cols, index=pd.bdate_range("2024-01-01", periods=n))


def test_sma_cross() -> None:
    f = frame(sma_50=[10, 11, 12, np.nan], sma_200=[11, 11, 11, 11])
    assert st.sma_cross(f).tolist() == [0, 0, 1, 0]


def test_momentum_12_1_skips_last_month() -> None:
    close = np.ones(300)
    close[:50] = 0.5  # price doubled ~250 sessions ago
    f = frame(close=list(close))
    pos = st.momentum_12_1(f)
    assert pos.iloc[:252].sum() == 0  # not enough history yet
    # at t=280: close[259] / close[28] - 1 = 1.0 > 0 -> long
    assert pos.iloc[280] == 1


def test_rsi_reversion_state_machine() -> None:
    f = frame(rsi_14=[50, 25, 40, 56, 29, np.nan, 20])
    assert st.rsi_reversion(f).tolist() == [0, 1, 1, 0, 1, 0, 1]


def test_trend_vol_filter() -> None:
    f = frame(close=[10, 12, 12, 12], sma_200=[11, 11, 11, 11], vol_regime=["low", "normal", "high", None])
    f["vol_regime"] = f["vol_regime"].astype("string")
    assert st.trend_vol_filter(f).tolist() == [0, 1, 0, 1]


def test_vol_target() -> None:
    f = frame(hv_20=[0.30, 0.10, np.nan])
    assert st.vol_target(f).tolist() == pytest.approx([0.5, 1.0, 0.0])


def test_ml_signal_positions() -> None:
    probs = frame(sell=[0.2, 0.5, 0.3], hold=[0.3, 0.2, 0.35], buy=[0.5, 0.3, 0.35])
    assert st.ml_signal_positions(probs).tolist() == [1, 0, 0]  # ties are not a buy


def test_registry_lists_every_strategy() -> None:
    assert set(st.STRATEGIES) == {
        "buy_and_hold",
        "sma_cross",
        "momentum_12_1",
        "rsi_reversion",
        "trend_vol_filter",
        "vol_target",
        "ml_signal",
        "ppo_sizing",
    }
    assert st.STRATEGIES["ml_signal"].fn is None


@pytest.mark.parametrize("name", [n for n, s in st.STRATEGIES.items() if s.fn is not None])
@pytest.mark.parametrize(
    ("asset", "bench", "vix"), [("AAPL", "^GSPC", "^VIX"), ("RELIANCE.NS", "^NSEI", "^INDIAVIX")]
)
def test_strategies_have_no_lookahead(name: str, asset: str, bench: str, vix: str) -> None:
    f = build_features(cleaned_fixture(asset), cleaned_fixture(bench)["close"], cleaned_fixture(vix)["close"])
    fn = st.STRATEGIES[name].fn
    assert fn is not None
    full = fn(f)
    for cut in (10, 120, 230):
        pd.testing.assert_series_equal(full.iloc[:cut], fn(f.iloc[:cut]), check_names=False)
