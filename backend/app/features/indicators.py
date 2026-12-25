"""Technical Indicators.

Inputs are pandas Series/DataFrames from the cleaning pipeline (columns open, high, low, close, volume). Every indicator
returns NaN during its warm-up window instead of a partial value, and never back-fills.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MOMENTUM_WINDOWS = (21, 63, 126, 252)  # ~1, 3, 6, 12 months of sessions


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False, min_periods=span).mean()


def wilder_smooth(values: pd.Series, window: int) -> pd.Series:
    """Wilder's moving average (alpha = 1/window), used by RSI and ATR."""
    return values.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    avg_gain = wilder_smooth(delta.clip(lower=0), window)
    avg_loss = wilder_smooth(-delta.clip(upper=0), window)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        out = 100 - 100 / (1 + rs)
    out = out.where(avg_loss != 0, 100.0)  # only gains -> 100
    out = out.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)  # flat -> 50
    return out.where(avg_gain.notna())


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def bollinger(close: pd.Series, window: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, window)
    sd = close.rolling(window, min_periods=window).std(ddof=0)  # Bollinger's convention
    upper, lower = mid + k * sd, mid - k * sd
    width = (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {
            "bb_mid": mid,
            "bb_upper": upper,
            "bb_lower": lower,
            "bb_pct_b": (close - lower) / width,
            "bb_bandwidth": width / mid,
        }
    )


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1, skipna=True)


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.Series:
    return wilder_smooth(true_range(high, low, close), window)


def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_window: int = 14,
    d_window: int = 3,
) -> pd.DataFrame:
    lowest = low.rolling(k_window, min_periods=k_window).min()
    highest = high.rolling(k_window, min_periods=k_window).max()
    k = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    d = k.rolling(d_window, min_periods=d_window).mean()
    return pd.DataFrame({"stoch_k": k, "stoch_d": d})


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = pd.Series(np.sign(close.diff()), index=close.index).fillna(0.0)
    return (direction * volume).cumsum()


def momentum(close: pd.Series, window: int) -> pd.Series:
    """Simple return over the last `window` sessions."""
    return close / close.shift(window) - 1


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a cleaned OHLCV frame with all technical indicator columns."""
    out = df.copy()
    c, h, lo, v = out["close"], out["high"], out["low"], out["volume"]

    out["log_return"] = np.log(c).diff()
    for w in (20, 50, 200):
        out[f"sma_{w}"] = sma(c, w)
    out["ema_12"] = ema(c, 12)
    out["ema_26"] = ema(c, 26)
    out["dist_sma_50"] = c / out["sma_50"] - 1
    out["dist_sma_200"] = c / out["sma_200"] - 1
    out["sma_50_vs_200"] = out["sma_50"] / out["sma_200"] - 1

    out["rsi_14"] = rsi(c, 14)
    out = out.join(macd(c))
    out = out.join(bollinger(c))
    out = out.join(stochastic(h, lo, c))

    out["atr_14"] = atr(h, lo, c, 14)
    out["atr_pct"] = out["atr_14"] / c

    for w in MOMENTUM_WINDOWS:
        out[f"mom_{w}"] = momentum(c, w)

    # Up to 252 sessions back; needs at least 20 sessions of history.
    out["pct_from_high_252"] = c / h.rolling(252, min_periods=20).max() - 1
    out["pct_from_low_252"] = c / lo.rolling(252, min_periods=20).min() - 1

    out["obv"] = obv(c, v)
    avg_vol = v.rolling(20, min_periods=20).mean().replace(0, np.nan)
    out["rel_volume_20"] = v / avg_vol
    return out
