from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app.data import service as service_module
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.data.sessions import last_closed_session

from .agent_helpers import make_settings


@pytest.mark.parametrize(
    ("market", "now", "expected"),
    [
        ("US", "2026-12-23T20:00", "2026-12-22"),  # still trading
        ("US", "2026-12-23T21:05", "2026-12-22"),  # closed five minutes ago: not final yet
        ("US", "2026-12-23T21:20", "2026-12-23"),
        ("US", "2026-12-24T18:20", "2026-12-24"),  # early close on Christmas Eve
        ("US", "2026-12-27T12:00", "2026-12-24"),  # holiday, then weekend
        ("IN", "2026-12-24T09:00", "2026-12-23"),
        ("IN", "2026-12-24T10:20", "2026-12-24"),
        ("IN", "2026-12-27T12:00", "2026-12-24"),
    ],
)
def test_last_finished_trading_day(market: str, now: str, expected: str) -> None:
    at = datetime.fromisoformat(now).replace(tzinfo=UTC)
    assert last_closed_session(MarketCode(market), at) == date.fromisoformat(expected)


async def test_an_unfinished_day_shows_the_previous_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Provider:
        name = "fake"
        calls = 0

        def get_history(self, symbol: str, period: str, interval: str) -> pd.DataFrame:
            self.calls += 1
            days = pd.bdate_range(end="2026-12-23", periods=60, name="date")
            prices: dict[str, Any] = {c: 100.0 for c in ("open", "high", "low", "close")}
            return pd.DataFrame(prices | {"volume": 1000}, index=days)

    clock = datetime(2026, 12, 23, 18, tzinfo=UTC)
    monkeypatch.setattr(service_module.time, "time", lambda: clock.timestamp())
    provider: Any = Provider()
    service = MarketDataService(make_settings(tmp_path), providers={MarketCode.US: provider})
    put = service.cache.put
    monkeypatch.setattr(service.cache, "put", lambda *a: (put(*a), clock.timestamp())[1])
    get = service.cache.get

    def cached(*args: Any) -> Any:
        hit = get(*args)
        return None if hit is None else (hit[0], opened)

    monkeypatch.setattr(service.cache, "get", cached)
    opened = clock.timestamp()

    during = await service.get_history("AAPL")
    assert during.series.frame.index[-1] == pd.Timestamp("2026-12-22")
    assert (await service.get_history("AAPL")).from_cache and provider.calls == 1

    clock = datetime(2026, 12, 23, 22, tzinfo=UTC)  # after the close: fetched again, now complete
    after = await service.get_history("AAPL")
    assert provider.calls == 2 and after.series.frame.index[-1] == pd.Timestamp("2026-12-23")
