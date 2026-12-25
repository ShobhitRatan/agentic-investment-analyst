"""Volatility measures, regime labels, and the volatility cone.

All volatilities are annualized with sqrt(TRADING_DAYS). The same 252-day convention is used for the US and India
so numbers are comparable across markets.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
CONE_WINDOWS = (10, 20, 60, 120, 252)
EWMA_LAMBDA = 0.94  # RiskMetrics daily decay

# Percentile of current 20-day vol within the last year -> regime label.
REGIME_BINS = (0.0, 0.25, 0.75, 0.95, 1.0)
REGIME_LABELS = ("low", "normal", "high", "crisis")


def _ln(series: pd.Series) -> pd.Series:
    return pd.Series(np.log(series), index=series.index)


def _annualized_sqrt(variance: pd.Series, periods: int) -> pd.Series:
    return pd.Series(np.sqrt(variance) * math.sqrt(periods), index=variance.index)


def log_returns(close: pd.Series) -> pd.Series:
    return _ln(close).diff()


def close_to_close_vol(
    close: pd.Series, window: int, periods: int = TRADING_DAYS
) -> pd.Series:
    r = log_returns(close)
    return r.rolling(window, min_periods=window).std(ddof=1) * math.sqrt(periods)


def parkinson_vol(
    high: pd.Series, low: pd.Series, window: int, periods: int = TRADING_DAYS
) -> pd.Series:
    """Range-based estimator; uses the high/low range, ~5x more efficient than close-only."""
    hl2 = _ln(high / low) ** 2
    mean = hl2.rolling(window, min_periods=window).mean()
    return _annualized_sqrt(mean / (4 * math.log(2)), periods)


def garman_klass_vol(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int,
    periods: int = TRADING_DAYS,
) -> pd.Series:
    term = 0.5 * _ln(high / low) ** 2 - (2 * math.log(2) - 1) * _ln(close / open_) ** 2
    mean = term.rolling(window, min_periods=window).mean().clip(lower=0)
    return _annualized_sqrt(mean, periods)


def ewma_vol(
    close: pd.Series, lam: float = EWMA_LAMBDA, periods: int = TRADING_DAYS
) -> pd.Series:
    r2 = log_returns(close) ** 2
    var = r2.ewm(alpha=1 - lam, adjust=False, min_periods=20).mean()
    return _annualized_sqrt(var, periods)


def downside_vol(
    close: pd.Series, window: int, periods: int = TRADING_DAYS
) -> pd.Series:
    """Semi-deviation of negative returns (target 0)."""
    neg = log_returns(close).clip(upper=0)
    mean_sq = (neg**2).rolling(window, min_periods=window).mean()
    return _annualized_sqrt(mean_sq, periods)


def rolling_percentile(
    series: pd.Series, lookback: int = TRADING_DAYS, min_periods: int = 60
) -> pd.Series:
    """Where today's value ranks within the trailing window (0..1, 1 = highest)."""
    return series.rolling(lookback, min_periods=min_periods).rank(pct=True)


def vol_regime(percentile: pd.Series) -> pd.Series:
    labels = pd.cut(
        percentile,
        bins=list(REGIME_BINS),
        labels=list(REGIME_LABELS),
        include_lowest=True,
    )
    return labels.astype("string")


@dataclass(frozen=True)
class ConeRow:
    window: int
    min: float
    p25: float
    median: float
    p75: float
    max: float
    current: float
    observations: int


def volatility_cone(
    close: pd.Series,
    windows: Sequence[int] = CONE_WINDOWS,
    periods: int = TRADING_DAYS,
) -> list[ConeRow]:
    """Distribution of realized vol per window over the available history.

    Windows without at least one full observation are skipped.
    """
    rows: list[ConeRow] = []
    for w in windows:
        vol = close_to_close_vol(close, w, periods).dropna()
        if vol.empty:
            continue
        q = vol.quantile([0.25, 0.5, 0.75])
        rows.append(
            ConeRow(
                window=w,
                min=float(vol.min()),
                p25=float(q.loc[0.25]),
                median=float(q.loc[0.5]),
                p75=float(q.loc[0.75]),
                max=float(vol.max()),
                current=float(vol.iloc[-1]),
                observations=len(vol),
            )
        )
    return rows


def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of a cleaned OHLCV frame with volatility columns added."""
    out = df.copy()
    o, h, lo, c = out["open"], out["high"], out["low"], out["close"]
    out["hv_20"] = close_to_close_vol(c, 20)
    out["hv_60"] = close_to_close_vol(c, 60)
    out["parkinson_20"] = parkinson_vol(h, lo, 20)
    out["garman_klass_20"] = garman_klass_vol(o, h, lo, c, 20)
    out["ewma_vol"] = ewma_vol(c)
    out["downside_vol_60"] = downside_vol(c, 60)
    out["hv_ratio_20_60"] = out["hv_20"] / out["hv_60"]  # >1: vol expanding
    out["hv_20_pct_1y"] = rolling_percentile(out["hv_20"])
    out["vol_regime"] = vol_regime(out["hv_20_pct_1y"])
    return out
