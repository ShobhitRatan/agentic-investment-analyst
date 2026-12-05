"""Cleaning pipeline: raw provider OHLCV -> validated, calendar-aligned series + quality report.

Order (each step records what it did in the DataQualityReport):
    1. Normalize index to exchange-local trading dates; sort; drop duplicate dates.
    2. Drop rows with no OHLC at all.
    3. Validate and repair: missing close -> drop; missing open/high/low -> set to close;
       missing volume -> 0; non-positive prices / negative volume -> drop;
       small OHLC inconsistencies (<= 0.5%, adjustment rounding) -> repair, larger -> drop.
    4. (daily only) Align to the market's trading calendar: holidays are not gaps; runs of up to
       ``max_ffill_sessions`` missing sessions are forward-filled and marked; longer runs are reported
       as gaps. Validation runs before filling so a bad row is never copied forward.
    5. Flag (never remove) extreme single-day returns as possible bad ticks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from app.data.markets import MarketProfile
from app.schemas.market import (
    DataQualityReport,
    DroppedRow,
    Gap,
    Interval,
    SuspectReturn,
)

log = logging.getLogger(__name__)

PRICE_COLS = ["open", "high", "low", "close"]
OHLCV_COLS = [*PRICE_COLS, "volume"]
REPAIR_TOLERANCE = 0.005  # 0.5% of close
MAX_GAP_FRACTION = 0.10


@dataclass
class CleanedSeries:
    frame: (
        pd.DataFrame
    )  # index "date"; columns open, high, low, close, volume, filled, suspect
    report: DataQualityReport


@lru_cache(maxsize=8)
def _calendar(name: str) -> Any:
    import pandas_market_calendars as mcal

    return mcal.get_calendar(name)


def trading_sessions(
    calendar_name: str, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DatetimeIndex:
    days = _calendar(calendar_name).valid_days(
        start_date=start.date(), end_date=end.date()
    )
    idx = pd.DatetimeIndex(days)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def clean_ohlcv(
    raw: pd.DataFrame,
    profile: MarketProfile,
    interval: Interval = "1d",
    *,
    max_ffill_sessions: int = 2,
    outlier_z_threshold: float = 8.0,
    min_usable_rows: int = 30,
) -> CleanedSeries:
    report = DataQualityReport(rows_in=len(raw), rows_out=0)
    df = _normalize(raw, profile, report)
    df = _drop_empty(df, report)
    df = _validate_and_repair(df, report)
    df["filled"] = False
    if interval == "1d" and not df.empty:
        df = _align_to_calendar(df, profile, report, max_ffill_sessions)
    df["suspect"] = False
    _flag_outliers(df, report, outlier_z_threshold)

    report.rows_out = len(df)
    if not df.empty:
        report.start = df.index[0].date()
        report.end = df.index[-1].date()
    if report.rows_out < min_usable_rows:
        report.is_usable = False
        report.warnings.append(
            f"Only {report.rows_out} rows after cleaning (need {min_usable_rows})."
        )
    return CleanedSeries(frame=df, report=report)


# --- steps ----------------------------------------------------------------------------------


def _normalize(
    raw: pd.DataFrame, profile: MarketProfile, report: DataQualityReport
) -> pd.DataFrame:
    df = raw.rename(columns=str.lower)
    missing = [c for c in OHLCV_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing columns: {missing}")
    df = df[OHLCV_COLS].astype(float)

    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(profile.timezone).tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"

    df = df.sort_index()
    dupes = df.index.duplicated(keep="last")
    report.duplicates_dropped = int(dupes.sum())
    return df[~dupes]


def _drop_empty(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    empty = df[PRICE_COLS].isna().all(axis=1)
    report.empty_rows_dropped = int(empty.sum())
    return df[~empty]


def _validate_and_repair(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    df = df.copy()
    drop_reasons: dict[pd.Timestamp, str] = {}

    def mark(mask: pd.Series, reason: str) -> None:
        for ts in df.index[mask.to_numpy()]:
            drop_reasons.setdefault(ts, reason)

    mark(df["close"].isna(), "missing close")

    repaired = pd.Series(False, index=df.index)
    for col in ["open", "high", "low"]:
        gap = df[col].isna() & df["close"].notna()
        df.loc[gap, col] = df.loc[gap, "close"]
        repaired |= gap
    vol_gap = df["volume"].isna()
    df.loc[vol_gap, "volume"] = 0.0
    repaired |= vol_gap

    mark((df[PRICE_COLS] <= 0).any(axis=1), "non-positive price")
    mark(df["volume"] < 0, "negative volume")

    body_hi = df[["open", "close"]].max(axis=1)
    body_lo = df[["open", "close"]].min(axis=1)
    breach = (
        pd.concat(
            [body_hi - df["high"], df["low"] - body_lo, df["low"] - df["high"]], axis=1
        ).max(axis=1)
        / df["close"]
    )
    inconsistent = breach > 0
    mark(
        inconsistent & (breach > REPAIR_TOLERANCE),
        "high/low inconsistent with open/close",
    )

    fixable = inconsistent & (breach <= REPAIR_TOLERANCE)
    df.loc[fixable, "high"] = df.loc[fixable, PRICE_COLS].max(axis=1)
    df.loc[fixable, "low"] = df.loc[fixable, PRICE_COLS].min(axis=1)
    repaired |= fixable

    dropped = pd.Index(sorted(drop_reasons))
    report.invalid_rows_dropped = [
        DroppedRow(date=ts.date(), reason=drop_reasons[ts]) for ts in dropped
    ]
    report.repaired_rows = int((repaired & ~df.index.isin(dropped)).sum())
    if len(dropped):
        log.warning("cleaning: dropped %d invalid rows", len(dropped))
    return df.drop(index=dropped)


def _align_to_calendar(
    df: pd.DataFrame, profile: MarketProfile, report: DataQualityReport, max_ffill: int
) -> pd.DataFrame:
    try:
        sessions = trading_sessions(profile.calendar, df.index[0], df.index[-1])
    except Exception as exc:  # calendar data missing for a period: keep data, say so
        report.warnings.append(
            f"Trading calendar {profile.calendar} unavailable ({exc}); gaps not checked."
        )
        return df

    unexpected = df.index.difference(sessions)

    # Yahoo sometimes emits a flat, zero-volume placeholder bar on a market holiday: drop those.
    off = df.loc[unexpected]
    placeholder = (off["volume"] == 0) & off[PRICE_COLS].eq(off["close"], axis=0).all(
        axis=1
    )
    placeholder_dates = off.index[placeholder.to_numpy()]
    if len(placeholder_dates):
        report.invalid_rows_dropped.extend(
            DroppedRow(date=ts.date(), reason="placeholder bar on a market holiday")
            for ts in placeholder_dates
        )
        report.invalid_rows_dropped.sort(key=lambda r: r.date)
        df = df.drop(index=placeholder_dates)
        unexpected = unexpected.difference(placeholder_dates)

    report.unexpected_sessions = [ts.date() for ts in unexpected]
    if len(unexpected):
        report.warnings.append(
            f"{len(unexpected)} bars fall on dates the {profile.calendar} calendar marks as closed "
            "(kept; the calendar may be out of date)."
        )

    missing = sessions.difference(pd.DatetimeIndex(df.index))
    if missing.empty:
        return df

    positions = sessions.get_indexer(missing)
    runs = np.split(positions, np.where(np.diff(positions) != 1)[0] + 1)
    filled_rows = []
    total_gap_sessions = 0
    for run in runs:
        run_dates = sessions[run]
        if len(run) <= max_ffill:
            prev_close = float(df.loc[: run_dates[0], "close"].iloc[-1])
            for ts in run_dates:
                filled_rows.append(
                    {
                        "date": ts,
                        "open": prev_close,
                        "high": prev_close,
                        "low": prev_close,
                        "close": prev_close,
                        "volume": 0.0,
                        "filled": True,
                    }
                )
            report.filled_sessions.extend(ts.date() for ts in run_dates)
        else:
            total_gap_sessions += len(run)
            report.gaps.append(
                Gap(
                    start=run_dates[0].date(),
                    end=run_dates[-1].date(),
                    missing_sessions=len(run),
                )
            )

    if report.gaps:
        report.warnings.append(
            f"{len(report.gaps)} gap(s) longer than {max_ffill} sessions left unfilled."
        )
        if total_gap_sessions / len(sessions) > MAX_GAP_FRACTION:
            report.is_usable = False
            report.warnings.append(
                f"{total_gap_sessions} of {len(sessions)} sessions missing (> {MAX_GAP_FRACTION:.0%})."
            )

    if filled_rows:
        fill = pd.DataFrame(filled_rows).set_index("date")
        df = pd.concat([df, fill]).sort_index()
        df["filled"] = df["filled"].astype(bool)
    return df


def _flag_outliers(
    df: pd.DataFrame, report: DataQualityReport, threshold: float
) -> None:
    """Robust z-score (median / MAD) of daily log returns; flags but keeps the row."""
    if len(df) < 20:
        return
    log_ret = np.log(df["close"]).diff()
    med = log_ret.median()
    mad = (log_ret - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return
    z = (log_ret - med) / (1.4826 * mad)
    flagged = z.abs() > threshold
    df.loc[flagged, "suspect"] = True
    report.suspect_returns = [
        SuspectReturn(
            date=ts.date(),
            log_return=round(float(log_ret[ts]), 6),
            robust_z=round(float(z[ts]), 2),
        )
        for ts in df.index[flagged.to_numpy()]
    ]
    if report.suspect_returns:
        report.warnings.append(
            f"{len(report.suspect_returns)} extreme daily move(s) flagged as possible bad ticks "
            "(may also be genuine news/earnings moves)."
        )
