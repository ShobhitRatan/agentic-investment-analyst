from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

from app.data.provider import DataNotFoundError
from app.schemas.market import Interval, Period

# Tests must never touch the shared database or a paid model, whatever backend/.env says.
for _name in ("DATABASE_URL", "PAPER_DATABASE_URL", "ANTHROPIC_API_KEY", "CHAT_API_KEY"):
    os.environ[_name] = ""

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_name(symbol: str) -> str:
    return symbol.replace("^", "IDX_").replace(".", "_") + "__1y_1d.csv"


def make_ohlcv(dates: Sequence[str] | pd.DatetimeIndex, closes: Sequence[float], tz: str) -> pd.DataFrame:
    """Yahoo-shaped frame: tz-aware midnight index, capitalized OHLCV columns, consistent bars."""
    idx = pd.DatetimeIndex(pd.to_datetime(list(dates))).tz_localize(tz)
    close = pd.Series(list(closes), index=idx, dtype=float)
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.98,
            "Close": close,
            "Volume": 1_000_000.0,
        }
    )


class FixtureProvider:
    """Serves recorded Yahoo responses from tests/fixtures; counts calls."""

    name = "fixture"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_history(self, symbol: str, period: Period, interval: Interval) -> pd.DataFrame:
        self.calls.append(symbol)
        path = FIXTURES / fixture_name(symbol)
        if not path.exists():
            raise DataNotFoundError(f"No fixture for {symbol}")
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True)
        return df


def cleaned_fixture(symbol: str) -> pd.DataFrame:
    """Recorded Yahoo data for `symbol`, run through the cleaning pipeline."""
    from app.data.cleaning import clean_ohlcv
    from app.data.markets import resolve_ticker

    raw = FixtureProvider().get_history(symbol, "1y", "1d")
    return clean_ohlcv(raw, resolve_ticker(symbol).profile).frame


@pytest.fixture
def fixture_provider() -> FixtureProvider:
    return FixtureProvider()
