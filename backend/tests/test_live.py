"""Smoke tests against the real Yahoo Finance API. Skipped by default; run with: pytest -m live"""

import pytest

from app.config import Settings
from app.data.service import MarketDataService


@pytest.mark.live
@pytest.mark.parametrize("ticker", ["AAPL", "RELIANCE.NS", "^NSEI"])
async def test_live_history(ticker: str, tmp_path) -> None:  # type: ignore[no-untyped-def]
    service = MarketDataService(Settings(_env_file=None, data_dir=tmp_path))
    result = await service.get_history(ticker, period="6mo")
    assert result.series.report.is_usable, result.series.report.warnings
    assert len(result.series.frame) > 100
