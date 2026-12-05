from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.data.cleaning import clean_ohlcv, trading_sessions
from app.data.markets import PROFILES, MarketCode

from .conftest import make_ohlcv

US = PROFILES[MarketCode.US]
IN = PROFILES[MarketCode.IN]

# NYSE, first half of July 2024: July 4 is a holiday.
US_JULY = ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05", "2024-07-08",
           "2024-07-09", "2024-07-10", "2024-07-11", "2024-07-12"]
# NSE, late Jan 2024: Jan 26 (Republic Day) is a holiday.
IN_JAN = ["2024-01-23", "2024-01-24", "2024-01-25", "2024-01-29", "2024-01-30",
          "2024-01-31", "2024-02-01", "2024-02-02"]


def clean(df: pd.DataFrame, profile=US, **kw):  # type: ignore[no-untyped-def]
    kw.setdefault("min_usable_rows", 1)
    return clean_ohlcv(df, profile, "1d", **kw)


def test_clean_series_passes_through_unchanged() -> None:
    raw = make_ohlcv(US_JULY, np.linspace(100, 108, len(US_JULY)), US.timezone)
    out = clean(raw)
    assert len(out.frame) == len(US_JULY)
    assert list(out.frame.columns) == ["open", "high", "low", "close", "volume", "filled", "suspect"]
    assert out.frame.index[0] == pd.Timestamp("2024-07-01")  # exchange-local date, tz-naive
    assert out.report.gaps == [] and out.report.filled_sessions == [] and out.report.warnings == []
    assert out.report.is_usable


@pytest.mark.parametrize(("profile", "dates"), [(US, US_JULY), (IN, IN_JAN)])
def test_exchange_holidays_are_not_gaps(profile, dates) -> None:  # type: ignore[no-untyped-def]
    out = clean(make_ohlcv(dates, range(100, 100 + len(dates)), profile.timezone), profile)
    assert out.report.filled_sessions == []
    assert out.report.gaps == []


def test_utc_timestamps_map_to_exchange_local_dates() -> None:
    # A bar stamped 2024-01-23 00:00 IST is 2024-01-22 18:30 UTC; it must stay the 23rd.
    raw = make_ohlcv(IN_JAN, range(100, 108), IN.timezone)
    raw.index = raw.index.tz_convert("UTC")
    out = clean(raw, IN)
    assert out.frame.index[0] == pd.Timestamp("2024-01-23")


def test_duplicates_and_empty_rows_dropped() -> None:
    raw = make_ohlcv(US_JULY, range(100, 109), US.timezone)
    raw = pd.concat([raw, raw.iloc[[2]]])  # duplicate date
    raw.iloc[4, :4] = np.nan  # all-NaN OHLC on 2024-07-08
    out = clean(raw)
    assert out.report.duplicates_dropped == 1
    assert out.report.empty_rows_dropped == 1
    assert out.report.filled_sessions == [date(2024, 7, 8)]  # 1-session hole is forward-filled


def test_short_gap_forward_filled_and_marked() -> None:
    dates = [d for d in US_JULY if d not in ("2024-07-08", "2024-07-09")]
    raw = make_ohlcv(dates, range(100, 100 + len(dates)), US.timezone)
    out = clean(raw)
    assert out.report.filled_sessions == [date(2024, 7, 8), date(2024, 7, 9)]
    filled = out.frame[out.frame["filled"]]
    prev_close = out.frame.loc["2024-07-05", "close"]
    assert (filled[["open", "high", "low", "close"]] == prev_close).all().all()
    assert (filled["volume"] == 0).all()


def test_long_gap_reported_not_filled() -> None:
    dates = [d for d in US_JULY if d not in ("2024-07-08", "2024-07-09", "2024-07-10")]
    out = clean(make_ohlcv(dates, range(100, 100 + len(dates)), US.timezone))
    assert out.report.filled_sessions == []
    assert len(out.report.gaps) == 1
    gap = out.report.gaps[0]
    assert (gap.start, gap.end, gap.missing_sessions) == (date(2024, 7, 8), date(2024, 7, 10), 3)
    assert not out.frame["filled"].any()
    assert not out.report.is_usable  # 3 of 9 sessions missing > 10%


def test_holiday_placeholder_bar_dropped_but_real_off_calendar_bar_kept() -> None:
    raw = make_ohlcv(US_JULY, range(100, 109), US.timezone)
    # Flat zero-volume bar on July 4 (Yahoo placeholder) -> dropped
    placeholder = make_ohlcv(["2024-07-04"], [102], US.timezone)
    placeholder[["Open", "High", "Low"]] = 102.0
    placeholder["Volume"] = 0.0
    # Real-looking bar on a Saturday (calendar may be stale) -> kept, reported
    saturday = make_ohlcv(["2024-07-06"], [103], US.timezone)
    out = clean(pd.concat([raw, placeholder, saturday]))
    assert [(r.date, r.reason) for r in out.report.invalid_rows_dropped] == [
        (date(2024, 7, 4), "placeholder bar on a market holiday")
    ]
    assert out.report.unexpected_sessions == [date(2024, 7, 6)]
    assert pd.Timestamp("2024-07-06") in out.frame.index


def test_invalid_rows_dropped_and_small_errors_repaired() -> None:
    raw = make_ohlcv(US_JULY, range(100, 109), US.timezone)
    raw.loc[raw.index[1], "Close"] = -5.0  # non-positive price -> drop
    raw.loc[raw.index[3], "High"] = raw["Close"].iloc[3] * 0.90  # high far below close -> drop
    raw.loc[raw.index[5], "High"] = raw["Close"].iloc[5] * 0.999  # rounding-level -> repair
    raw.loc[raw.index[6], "Open"] = np.nan  # missing open -> repair from close
    out = clean(raw)
    reasons = {r.date: r.reason for r in out.report.invalid_rows_dropped}
    assert reasons == {
        date(2024, 7, 2): "non-positive price",
        date(2024, 7, 5): "high/low inconsistent with open/close",
    }
    assert out.report.repaired_rows == 2
    f = out.frame[~out.frame["filled"]]
    assert (f["high"] >= f[["open", "close"]].max(axis=1)).all()
    assert (f["low"] <= f[["open", "close"]].min(axis=1)).all()
    # dropped rows become 1-session holes that are filled from the *previous valid* close
    assert date(2024, 7, 2) in out.report.filled_sessions


def test_extreme_move_flagged_not_removed() -> None:
    sessions = trading_sessions("NYSE", pd.Timestamp("2024-03-01"), pd.Timestamp("2024-06-28"))
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(sessions))))
    closes[40] *= 3.0  # bad tick spike, reverts next day
    out = clean(make_ohlcv(sessions, closes, US.timezone))
    flagged = {s.date for s in out.report.suspect_returns}
    assert sessions[40].date() in flagged
    assert len(out.frame) == len(sessions)  # nothing removed
    assert out.frame["suspect"].sum() == len(flagged)


def test_too_few_rows_unusable() -> None:
    out = clean_ohlcv(make_ohlcv(US_JULY, range(100, 109), US.timezone), US, "1d", min_usable_rows=30)
    assert not out.report.is_usable
    assert any("Only 9 rows" in w for w in out.report.warnings)


def test_weekly_interval_skips_calendar() -> None:
    raw = make_ohlcv(["2024-07-01", "2024-07-08", "2024-07-15"], [100, 101, 102], US.timezone)
    out = clean_ohlcv(raw, US, "1wk", min_usable_rows=1)
    assert out.report.gaps == [] and out.report.filled_sessions == []


def test_missing_columns_raise() -> None:
    raw = make_ohlcv(US_JULY, range(100, 109), US.timezone).drop(columns="Volume")
    with pytest.raises(ValueError, match="volume"):
        clean(raw)
