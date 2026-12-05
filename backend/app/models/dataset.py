"""Turn per-ticker feature frames into one (date, ticker) training panel."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from app.models.labels import GROWTH_HORIZONS, forward_log_return, signal_labels

# Scale-free features only (ratios, percentages, oscillators), so one model can learn from
# a $30 stock and a $3,000 stock. Price-level columns (sma_50, close, obv, ...) are excluded.
FEATURE_COLUMNS = [
    "log_return",
    "dist_sma_50",
    "dist_sma_200",
    "sma_50_vs_200",
    "rsi_14",
    "macd_pct",
    "macd_hist_pct",
    "bb_pct_b",
    "bb_bandwidth",
    "stoch_k",
    "stoch_d",
    "atr_pct",
    "mom_21",
    "mom_63",
    "mom_126",
    "mom_252",
    "pct_from_high_252",
    "pct_from_low_252",
    "rel_volume_20",
    "hv_20",
    "hv_60",
    "parkinson_20",
    "garman_klass_20",
    "ewma_vol",
    "downside_vol_60",
    "hv_ratio_20_60",
    "hv_20_pct_1y",
    "beta_60",
    "corr_60",
    "rel_strength_63",
    "bench_mom_21",
    "volidx_level",
    "volidx_pct_1y",
    "volidx_change_5",
]


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Feature frame (from FeatureService) -> model inputs in a fixed column order.

    Columns that are missing (e.g. volatility index unavailable) become NaN; LightGBM
    handles NaN natively.
    """
    f = frame.copy()
    if {"macd", "macd_hist", "close"} <= set(f.columns):
        f["macd_pct"] = f["macd"] / f["close"]
        f["macd_hist_pct"] = f["macd_hist"] / f["close"]
    return f.reindex(columns=FEATURE_COLUMNS).astype(float)


@dataclass
class Panel:
    X: pd.DataFrame  # MultiIndex (date, ticker), sorted by date
    y_signal: pd.Series  # 0 sell / 1 hold / 2 buy, NaN where unknown
    fwd_signal_return: pd.Series  # forward log return over the signal horizon
    y_growth: dict[int, pd.Series]  # horizon -> forward log return

    @property
    def dates(self) -> pd.Index:
        return self.X.index.get_level_values("date")

    @property
    def unique_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.dates.unique()).sort_values()


def build_panel(frames: Mapping[str, pd.DataFrame], horizon: int, vol_multiple: float) -> Panel:
    parts = []
    for ticker, frame in frames.items():
        close = frame["close"]
        part = model_features(frame)
        part["_y"] = signal_labels(close, frame["hv_20"], horizon, vol_multiple)
        part["_fwd"] = forward_log_return(close, horizon)
        for h in GROWTH_HORIZONS:
            part[f"_g{h}"] = forward_log_return(close, h)
        part.index = pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(frame.index), [ticker] * len(frame)], names=["date", "ticker"]
        )
        parts.append(part)
    if not parts:
        raise ValueError("No feature frames to build a panel from")
    full = pd.concat(parts).sort_index(level=["date", "ticker"])
    return Panel(
        X=full[FEATURE_COLUMNS],
        y_signal=full["_y"],
        fwd_signal_return=full["_fwd"],
        y_growth={h: full[f"_g{h}"] for h in GROWTH_HORIZONS},
    )
