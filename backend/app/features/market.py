"""Features relative to the market: beta, correlation, relative strength, volatility index.

The benchmark and volatility index come from the stock's MarketProfile
(US: ^GSPC + ^VIX, India: ^NSEI + ^INDIAVIX).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.features.indicators import momentum
from app.features.volatility import rolling_percentile


def align_to(index: pd.DatetimeIndex, other: pd.Series) -> pd.Series:
    """Put `other` on `index`, carrying the last known value forward (never backward)."""
    union = index.union(pd.DatetimeIndex(other.index))
    return other.reindex(union).ffill().reindex(index)


def rolling_beta(asset_ret: pd.Series, bench_ret: pd.Series, window: int) -> pd.Series:
    cov = asset_ret.rolling(window, min_periods=window).cov(bench_ret)
    var = bench_ret.rolling(window, min_periods=window).var()
    return cov / var.replace(0, np.nan)


def rolling_corr(asset_ret: pd.Series, bench_ret: pd.Series, window: int) -> pd.Series:
    return asset_ret.rolling(window, min_periods=window).corr(bench_ret)


def add_market_features(
    df: pd.DataFrame,
    benchmark_close: pd.Series | None,
    volatility_index_close: pd.Series | None = None,
) -> pd.DataFrame:
    """Return a copy of `df` with market-relative columns. Missing inputs are skipped."""
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)

    if benchmark_close is not None and not benchmark_close.empty:
        bench = align_to(idx, benchmark_close)
        a_ret = np.log(out["close"]).diff()
        b_ret = np.log(bench).diff()
        out["beta_60"] = rolling_beta(a_ret, b_ret, 60)
        out["corr_60"] = rolling_corr(a_ret, b_ret, 60)
        out["rel_strength_63"] = momentum(out["close"], 63) - momentum(bench, 63)
        out["bench_mom_21"] = momentum(bench, 21)

    if volatility_index_close is not None and not volatility_index_close.empty:
        vix = align_to(idx, volatility_index_close)
        out["volidx_level"] = vix
        out["volidx_pct_1y"] = rolling_percentile(vix)
        out["volidx_change_5"] = vix / vix.shift(5) - 1
    return out
