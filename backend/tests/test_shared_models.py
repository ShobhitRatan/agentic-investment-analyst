from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from app.allocator.live import ALLOCATOR, DAILY_FILE
from app.allocator.panel import MARKET_STATE
from app.allocator.policy import AllocatorPolicy, StateScaler
from app.backtest.service import PPO
from app.data.markets import MarketCode
from app.models.registry import ModelRegistry
from app.paper import daily
from app.paper.models import claim_training, pack, sync_models, unpack
from app.paper.store import PaperStore
from app.rl.data import MARKET_FEATURES, Scaler
from app.rl.policy import SizingPolicy
from app.rl.simulator import Economics
from tests.agent_helpers import make_settings

US = MarketCode.US


def network(inputs: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(4, inputs)), rng.normal(size=4)), (rng.normal(size=(5, 4)), rng.normal(size=5))]


def sizing() -> SizingPolicy:
    n = len(MARKET_FEATURES)
    networks = [network(n + 2, s) for s in (0, 1)]
    return SizingPolicy(networks, Scaler(np.zeros(n), np.ones(n)), Economics(5, 0.04))


def allocator() -> AllocatorPolicy:
    n = len(MARKET_STATE)
    return AllocatorPolicy([network(n, 3)], StateScaler(np.zeros(n), np.ones(n)))


@pytest.fixture
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    s = PaperStore(tmp_path / "paper.sqlite")
    yield s
    s.close()


@pytest.mark.parametrize(("name", "model"), [(PPO, sizing()), (ALLOCATOR, allocator())])
def test_a_shared_agent_is_exactly_the_same(name: str, model: SizingPolicy | AllocatorPolicy) -> None:
    copy = unpack(name, pack(model))
    assert type(copy) is type(model)
    for a, b in zip(model.networks, copy.networks, strict=True):
        for (w, x), (v, y) in zip(a, b, strict=True):
            assert np.array_equal(w, v) and np.array_equal(x, y) and w.dtype == v.dtype
    assert np.array_equal(model.scaler.std, copy.scaler.std)
    if isinstance(model, SizingPolicy) and isinstance(copy, SizingPolicy):
        assert model.econ == copy.econ


def test_an_agent_trained_on_one_computer_reaches_the_other(store: PaperStore, tmp_path: Path) -> None:
    mac, windows = ModelRegistry(tmp_path / "mac"), ModelRegistry(tmp_path / "windows")
    agent = mac.save("US", PPO, sizing(), {"sharpe": 1.0}, {})
    portfolio = mac.save("US", ALLOCATOR, allocator(), {"risks": {}}, {})
    mac.file("US", ALLOCATOR, portfolio, DAILY_FILE).write_bytes(b"returns")
    mac.promote("US", ALLOCATOR, portfolio)
    assert sync_models(store, mac, "US") == "2 agents shared"
    assert sync_models(store, windows, "US") == "2 agents fetched"
    assert sync_models(store, windows, "US") is None
    assert windows.latest_version("US", PPO) == agent
    assert windows.current_version("US", PPO) is None
    assert windows.current_version("US", ALLOCATOR) == portfolio
    assert windows.file("US", ALLOCATOR, portfolio, DAILY_FILE).read_bytes() == b"returns"
    assert windows.record("US", PPO, agent)["metrics"] == {"sharpe": 1.0}


def test_versions_that_are_not_versions_are_ignored(store: PaperStore, tmp_path: Path) -> None:
    store.execute(
        "INSERT INTO shared_models VALUES (?, ?, ?, ?, ?, ?, ?)", "US", PPO, "../../evil", 1, b"", "{}", None
    )
    registry = ModelRegistry(tmp_path / "models")
    assert sync_models(store, registry, "US") is None
    assert not (tmp_path / "models").exists()


def test_only_one_computer_trains_at_a_time(store: PaperStore) -> None:
    now = datetime(2026, 12, 30, 23, tzinfo=UTC)
    assert claim_training(store, "US", PPO, now)
    assert not claim_training(store, "US", PPO, now + timedelta(hours=2))
    assert claim_training(store, "IN", PPO, now)
    assert claim_training(store, "US", PPO, now + timedelta(hours=24))  # the first one failed


def test_retraining_runs_once_and_shares_the_result(
    store: PaperStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained: list[str] = []

    def train(_store: PaperStore, registry: ModelRegistry, market: MarketCode, _as_of: str) -> str:
        trained.append(PPO)
        return registry.save(market.value, PPO, sizing(), {}, {})

    def train_portfolio(registry: ModelRegistry, market: MarketCode) -> str:
        trained.append(ALLOCATOR)
        registry.save(market.value, ALLOCATOR, allocator(), {}, {})
        return "portfolio agent retrained, no change"

    monkeypatch.setattr(daily, "retrain", train)
    monkeypatch.setattr(daily, "retrain_portfolio_agent", train_portfolio)
    base = make_settings(tmp_path)
    mac, windows = (
        base.model_copy(update={"model_dir": tmp_path / d, "model_reports_dir": None})
        for d in ("mac", "windows")
    )
    assert "retrained" in (daily.retrain_market(mac, store, US) or "")
    assert daily.retrain_market(windows, store, US) is None
    assert trained == [PPO, ALLOCATOR]
    assert ModelRegistry(windows.model_dir).latest_version("US", PPO)
