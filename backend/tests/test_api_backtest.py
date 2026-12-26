from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.main import create_app
from app.models.registry import OOS_PREDICTIONS_FILE, ModelRegistry

from .conftest import FixtureProvider, cleaned_fixture


def make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
        model_reports_dir=tmp_path / "reports",
    )
    provider = FixtureProvider()
    service = MarketDataService(settings, providers={MarketCode.US: provider, MarketCode.IN: provider})
    return TestClient(create_app(settings, service))


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def post(client: TestClient, **body: object) -> dict:  # type: ignore[type-arg]
    r = client.post("/api/backtest", json={"period": "1y", **body})
    assert r.status_code == 200, r.text
    return r.json()  # type: ignore[no-any-return]


def test_strategies_endpoint(client: TestClient) -> None:
    names = {s["name"]: s for s in client.get("/api/backtest/strategies").json()}
    assert len(names) == 8 and names["ml_signal"]["needs_model"] is True


@pytest.mark.parametrize(
    ("ticker", "cost", "bench"), [("AAPL", 5.0, "^GSPC"), ("RELIANCE.NS", 25.0, "^NSEI")]
)
def test_backtest_uses_market_costs_and_benchmark(
    client: TestClient, ticker: str, cost: float, bench: str
) -> None:
    body = post(client, ticker=ticker, strategy="sma_cross")
    assert body["cost_bps"] == cost and body["benchmark_symbol"] == bench
    n = len(body["dates"])
    assert n > 200
    for key in ("strategy", "buy_and_hold", "benchmark"):
        assert len(body["equity"][key]) == n
    assert body["equity"]["buy_and_hold"][0] == pytest.approx(1.0)
    assert body["metrics"]["max_drawdown"] <= 0
    assert body["buy_and_hold"]["exposure"] == pytest.approx(1.0, abs=0.01)
    assert len(body["position"]) == n
    assert "Not investment advice" in body["disclaimer"]


def test_buy_and_hold_matches_price_change(client: TestClient) -> None:
    body = post(client, ticker="AAPL", strategy="buy_and_hold", cost_bps=0)
    close = cleaned_fixture("AAPL")["close"]
    first = pd.Timestamp(body["dates"][0])
    # held from the second day: return = last close / first close - 1
    assert body["metrics"]["total_return"] == pytest.approx(close.iloc[-1] / close.loc[first] - 1, rel=1e-9)


def test_cost_override_reduces_return(client: TestClient) -> None:
    cheap = post(client, ticker="AAPL", strategy="rsi_reversion", cost_bps=0)
    dear = post(client, ticker="AAPL", strategy="rsi_reversion", cost_bps=100)
    if cheap["metrics"]["trades"]:
        assert dear["metrics"]["total_return"] < cheap["metrics"]["total_return"]


def test_validation_errors(client: TestClient) -> None:
    assert client.post("/api/backtest", json={"ticker": "AAPL", "strategy": "magic"}).status_code == 422
    assert client.post("/api/backtest", json={"ticker": "AAPL", "execution_lag": 0}).status_code == 422
    assert client.post("/api/backtest", json={"ticker": "NOPE"}).status_code == 404


def test_ml_signal_without_model_is_refused(client: TestClient) -> None:
    r = client.post("/api/backtest", json={"ticker": "AAPL", "strategy": "ml_signal"})
    assert r.status_code == 422 and "No signal model trained for US" in r.json()["detail"]


def save_fake_oos(tmp_path: Path, ticker: str, promote: bool) -> str:
    dates = cleaned_fixture(ticker).index[-120:]
    idx = pd.MultiIndex.from_product([dates, [ticker]], names=["date", "ticker"])
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], len(idx))
    oos = pd.DataFrame(p, index=idx, columns=["sell", "hold", "buy"])
    reg = ModelRegistry(tmp_path / "models", tmp_path / "reports")
    version = reg.save("US", "signal", {"dummy": True}, {"backtest": {"tickers": 1}}, {})
    reg.save_frame("US", "signal", version, OOS_PREDICTIONS_FILE, oos)
    if promote:
        reg.promote("US", "signal", version)
    return version


def test_ml_signal_uses_only_out_of_sample_window(tmp_path: Path) -> None:
    save_fake_oos(tmp_path, "AAPL", promote=False)
    body = post(make_client(tmp_path), ticker="AAPL", strategy="ml_signal")
    assert len(body["dates"]) == 120
    assert any("out-of-sample period" in w for w in body["warnings"])
    assert any("not the promoted model" in w for w in body["warnings"])


def test_ml_signal_refuses_tickers_outside_training_universe(tmp_path: Path) -> None:
    save_fake_oos(tmp_path, "AAPL", promote=True)
    r = make_client(tmp_path).post("/api/backtest", json={"ticker": "^GSPC", "strategy": "ml_signal"})
    assert r.status_code == 422 and "training universe" in r.json()["detail"]
