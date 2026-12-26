from typing import Any

import pandas as pd
import pytest

from app.data import yahoo
from app.data.provider import DataNotFoundError, ProviderUnavailableError
from app.data.yahoo import YahooProvider

from .conftest import make_ohlcv


class FakeTicker:
    responses: list[Any] = []
    calls = 0

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def history(self, **kwargs: Any) -> pd.DataFrame:
        assert kwargs["auto_adjust"] is True
        FakeTicker.calls += 1
        r = FakeTicker.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    @property
    def info(self) -> dict[str, Any]:
        FakeTicker.calls += 1
        r = FakeTicker.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    @property
    def calendar(self) -> dict[str, Any]:
        return {}


@pytest.fixture(autouse=True)
def fake_yf(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeTicker.calls = 0
    monkeypatch.setattr(yahoo.yf, "Ticker", FakeTicker)
    # no real sleeping between retries
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)


def test_returns_ohlcv_only() -> None:
    df = make_ohlcv(["2024-07-01"], [100], "America/New_York").assign(Dividends=0.0)
    FakeTicker.responses = [df]
    out = YahooProvider().get_history("AAPL", "1y", "1d")
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_empty_response_is_not_found_without_retry() -> None:
    FakeTicker.responses = [pd.DataFrame()]
    with pytest.raises(DataNotFoundError):
        YahooProvider().get_history("NOPE.NS", "1y", "1d")
    assert FakeTicker.calls == 1


def test_transient_errors_are_retried() -> None:
    ok = make_ohlcv(["2024-07-01"], [100], "America/New_York")
    FakeTicker.responses = [ConnectionError("rate limited"), ConnectionError("again"), ok]
    out = YahooProvider(max_retries=4).get_history("AAPL", "1y", "1d")
    assert len(out) == 1 and FakeTicker.calls == 3


def test_fundamentals_retry_a_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        yahoo,
        "fundamentals_from_info",
        lambda symbol, info, calendar: {"symbol": symbol, "name": info["shortName"]},
    )
    FakeTicker.responses = [
        ConnectionError("Too Many Requests"),
        {"quoteType": "EQUITY", "shortName": "Apple Inc."},
    ]
    out = YahooProvider(max_retries=3).get_fundamentals("AAPL")
    assert out == {"symbol": "AAPL", "name": "Apple Inc."}
    assert FakeTicker.calls == 2


def test_gives_up_after_max_retries() -> None:
    FakeTicker.responses = [ConnectionError("down")] * 3
    with pytest.raises(ProviderUnavailableError, match="after 3 attempts"):
        YahooProvider(max_retries=3).get_history("AAPL", "1y", "1d")
