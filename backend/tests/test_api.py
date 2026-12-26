from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.main import create_app

from .conftest import FixtureProvider


@pytest.fixture
def client(tmp_path: Path, fixture_provider: FixtureProvider) -> TestClient:
    settings = Settings(_env_file=None, data_dir=tmp_path)
    service = MarketDataService(
        settings, providers={MarketCode.US: fixture_provider, MarketCode.IN: fixture_provider}
    )
    return TestClient(create_app(settings, service))


def test_health(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "ollama"
    assert "llm" in body and "llm_enabled" in body


def test_profiles(client: TestClient) -> None:
    codes = {p["code"]: p for p in client.get("/api/market/profiles").json()}
    assert codes["IN"]["currency_symbol"] == "\u20b9" and codes["US"]["benchmark"] == "^GSPC"


@pytest.mark.parametrize(
    ("ticker", "params", "symbol", "market", "currency"),
    [
        ("AAPL", {}, "AAPL", "US", "USD"),
        ("RELIANCE.NS", {}, "RELIANCE.NS", "IN", "INR"),
        ("TCS.BO", {}, "TCS.BO", "IN", "INR"),
        ("^NSEI", {}, "^NSEI", "IN", "INR"),
        ("^GSPC", {}, "^GSPC", "US", "USD"),
    ],
)
def test_history_from_recorded_data(  # type: ignore[no-untyped-def]
    client: TestClient, ticker, params, symbol, market, currency
) -> None:
    r = client.get(f"/api/market/{ticker}/history", params=params)
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["symbol"], body["market"], body["currency"]) == (symbol, market, currency)
    assert len(body["bars"]) > 200  # ~1 year of sessions
    assert body["quality"]["is_usable"] is True
    dates = [b["date"] for b in body["bars"]]
    assert dates == sorted(dates) and len(dates) == len(set(dates))
    for b in body["bars"]:
        assert b["low"] <= min(b["open"], b["close"]) and b["high"] >= max(b["open"], b["close"])


def test_bare_indian_symbol_with_market_param(client: TestClient) -> None:
    r = client.get("/api/market/RELIANCE/history", params={"market": "IN"})
    assert r.status_code == 200
    assert r.json()["symbol"] == "RELIANCE.NS"


def test_second_request_served_from_cache(client: TestClient, fixture_provider: FixtureProvider) -> None:
    client.get("/api/market/AAPL/history")
    client.get("/api/market/AAPL/history")
    assert fixture_provider.calls == ["AAPL"]


def test_errors(client: TestClient) -> None:
    assert client.get("/api/market/NOPE/history").status_code == 404
    assert client.get("/api/market/BAD;TICKER/history").status_code == 422
    assert client.get("/api/market/AAPL/history", params={"period": "7y"}).status_code == 422
