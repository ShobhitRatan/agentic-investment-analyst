from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.data.markets import MarketCode
from app.data.provider import DataNotFoundError
from app.data.service import MarketDataService
from app.main import create_app
from app.schemas.market import Interval, Period

from .conftest import FixtureProvider


def make_client(tmp_path: Path, provider: FixtureProvider) -> TestClient:
    settings = Settings(_env_file=None, data_dir=tmp_path)
    service = MarketDataService(settings, providers={MarketCode.US: provider, MarketCode.IN: provider})
    return TestClient(create_app(settings, service))


@pytest.fixture
def client(tmp_path: Path, fixture_provider: FixtureProvider) -> TestClient:
    return make_client(tmp_path, fixture_provider)


@pytest.mark.parametrize(
    ("ticker", "currency"), [("AAPL", "USD"), ("RELIANCE.NS", "INR"), ("TCS.BO", "INR")]
)
def test_indicators(client: TestClient, ticker: str, currency: str) -> None:
    r = client.get(f"/api/market/{ticker}/indicators")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["currency"] == currency
    n = len(body["dates"])
    assert n > 200
    for col in ["close", "rsi_14", "macd", "sma_50", "atr_pct", "hv_20", "beta_60", "volidx_level"]:
        assert len(body["series"][col]) == n, col
    assert "vol_regime" not in body["series"] and "volume" not in body["series"]
    assert body["series"]["sma_200"][0] is None  # warm-up is null, not NaN
    assert body["series"]["rsi_14"][-1] is not None
    assert body["warnings"] == [] or all("bad tick" in w for w in body["warnings"])


def test_period_trims_output(client: TestClient) -> None:
    full = client.get("/api/market/AAPL/indicators", params={"period": "1y"}).json()
    short = client.get("/api/market/AAPL/indicators", params={"period": "3mo"}).json()
    assert 55 <= len(short["dates"]) <= 70
    assert short["dates"][-1] == full["dates"][-1]
    # values are identical to the full run: trimming happens after computing
    assert short["series"]["sma_50"][-1] == full["series"]["sma_50"][-1]


@pytest.mark.parametrize("ticker", ["AAPL", "RELIANCE.NS"])
def test_volatility(client: TestClient, ticker: str) -> None:
    r = client.get(f"/api/market/{ticker}/volatility")
    assert r.status_code == 200, r.text
    body = r.json()
    snap = body["snapshot"]
    assert snap["regime"] in {"low", "normal", "high", "crisis"}
    assert snap["as_of"] == body["dates"][-1]
    assert 0 < snap["hv_20"] < 2 and snap["volidx_level"] > 0
    assert [c["window"] for c in body["cone"]] == [10, 20, 60, 120]  # 1y fixture: no 252
    for c in body["cone"]:
        assert c["min"] <= c["median"] <= c["max"]
    assert len(body["regimes"]) == len(body["dates"]) == len(body["series"]["hv_20"])


class NoVixProvider(FixtureProvider):
    def get_history(self, symbol: str, period: Period, interval: Interval) -> pd.DataFrame:
        if symbol in {"^VIX", "^INDIAVIX"}:
            raise DataNotFoundError(f"No data for {symbol}")
        return super().get_history(symbol, period, interval)


def test_missing_volatility_index_is_a_warning(tmp_path: Path) -> None:
    body = make_client(tmp_path, NoVixProvider()).get("/api/market/AAPL/volatility").json()
    assert any("^VIX unavailable" in w for w in body["warnings"])
    assert body["snapshot"]["volidx_level"] is None
    assert body["snapshot"]["hv_20"] is not None


def test_feature_errors(client: TestClient) -> None:
    assert client.get("/api/market/NOPE/indicators").status_code == 404
    assert client.get("/api/market/BAD;X/volatility").status_code == 422
