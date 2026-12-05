import numpy as np
import pandas as pd
import pytest

from app.features.market import add_market_features, align_to


def frame(close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"close": close})


def test_beta_and_correlation_for_levered_asset() -> None:
    idx = pd.bdate_range("2024-01-01", periods=120)
    rng = np.random.default_rng(1)
    bench_ret = rng.normal(0, 0.01, len(idx))
    bench = pd.Series(100 * np.exp(np.cumsum(bench_ret)), index=idx)
    asset = pd.Series(50 * np.exp(np.cumsum(2 * bench_ret)), index=idx)  # 2x the benchmark
    out = add_market_features(frame(asset), bench)
    assert out["beta_60"].iloc[-1] == pytest.approx(2.0)
    assert out["corr_60"].iloc[-1] == pytest.approx(1.0)
    assert out["beta_60"].iloc[:60].isna().all()


def test_align_carries_forward_never_backward() -> None:
    idx = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    other = pd.Series(
        [20.0, 22.0, 99.0],
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-02 12:00", "2024-01-05"]),
    )
    aligned = align_to(idx, other)
    # 01-01: nothing known yet; 01-03/04: last known value (22); 01-05 value never leaks back
    assert aligned.isna().iloc[0]
    assert aligned.iloc[1:].tolist() == [20.0, 22.0, 22.0]


def test_volatility_index_features() -> None:
    idx = pd.bdate_range("2024-01-01", periods=80)
    vix = pd.Series(np.linspace(10, 30, len(idx)), index=idx)
    out = add_market_features(frame(pd.Series(100.0, index=idx)), None, vix)
    assert out["volidx_level"].iloc[-1] == 30
    assert out["volidx_pct_1y"].iloc[-1] == 1.0
    assert out["volidx_change_5"].iloc[-1] == pytest.approx(30 / vix.iloc[-6] - 1)
    assert "beta_60" not in out


def test_missing_inputs_add_nothing() -> None:
    df = frame(pd.Series([1.0, 2.0]))
    assert list(add_market_features(df, None, None).columns) == ["close"]
