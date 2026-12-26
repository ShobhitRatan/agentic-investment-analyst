from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.features.service import build_features
from app.main import create_app
from app.models.dataset import build_panel
from app.models.growth_model import fit_growth_model
from app.models.registry import ModelRegistry
from app.models.signal_model import fit_signal_model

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


def train_fixture_models(
    tmp_path: Path, market: MarketCode, symbols: list[str], bench: str, vix: str
) -> None:
    b, v = cleaned_fixture(bench)["close"], cleaned_fixture(vix)["close"]
    frames = {s: build_features(cleaned_fixture(s), b, v) for s in symbols}
    panel = build_panel(frames, horizon=21, vol_multiple=0.5)
    labeled = panel.y_signal.notna()
    signal = fit_signal_model(panel.X[labeled], panel.y_signal[labeled], 21, {"n_estimators": 30})
    growth = fit_growth_model(panel.X, panel.y_growth, {"n_estimators": 30}, min_rows=100)
    reg = ModelRegistry(tmp_path / "models", tmp_path / "reports")
    for name, model in (("signal", signal), ("growth", growth)):
        reg.promote(market, name, reg.save(market, name, model, {"brier_skill": 0.01}, {}))


def test_forecast_without_trained_models_degrades_gracefully(tmp_path: Path) -> None:
    r = make_client(tmp_path).get("/api/market/AAPL/forecast")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["signal"] is None
    assert any("No validated signal model for US" in w for w in body["warnings"])
    assert [g["label"] for g in body["growth"]] == ["1M", "3M", "12M"]
    assert all(g["method"] == "gbm" for g in body["growth"])
    for g in body["growth"]:
        assert g["p10"] < g["p50"] < g["p90"]
    vol = body["volatility_forecast"]
    assert len(vol["term_structure_20d"]) == 20 and set(vol["avg_vol"]) == {"21", "63", "252"}
    assert body["regime"]["state"] in {"low", "normal", "high"}
    assert sum(body["regime"]["probs"].values()) == pytest.approx(1.0)
    assert "Not investment advice" in body["disclaimer"]


@pytest.mark.parametrize(
    ("market", "symbols", "bench", "vix", "ticker", "currency"),
    [
        (MarketCode.US, ["AAPL", "^GSPC"], "^GSPC", "^VIX", "AAPL", "USD"),
        (MarketCode.IN, ["RELIANCE.NS", "TCS.BO", "^NSEI"], "^NSEI", "^INDIAVIX", "TCS.BO", "INR"),
    ],
)
def test_forecast_with_trained_models(  # type: ignore[no-untyped-def]
    tmp_path: Path, market, symbols, bench, vix, ticker, currency
) -> None:
    train_fixture_models(tmp_path, market, symbols, bench, vix)
    body = make_client(tmp_path).get(f"/api/market/{ticker}/forecast").json()
    assert body["currency"] == currency
    sig = body["signal"]
    assert sig is not None and sig["horizon_days"] == 21
    assert set(sig["probs"]) == {"sell", "hold", "buy"}
    assert sum(sig["probs"].values()) == pytest.approx(1.0)
    assert body["growth"][0]["method"] == "blend"  # 1M has labels in the 1y fixture
    assert body["growth"][2]["method"] == "gbm"  # 12M does not
    assert body["growth_model_version"] is not None


def test_forecast_errors(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    assert client.get("/api/market/NOPE/forecast").status_code == 404
    assert client.get("/api/market/BAD;X/forecast").status_code == 422
