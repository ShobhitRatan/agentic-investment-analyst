import asyncio
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.backtest.service import PPO
from app.data.markets import PROFILES, MarketCode
from app.data.universes import index_universe
from app.models.registry import ModelRegistry
from app.models.vol_outlook import build_outlook_data, fit_vol_outlook
from app.paper import news
from app.paper.daily import ensure_champion, last_closed_session, record_decisions
from app.paper.scoring import (
    TRIAL_SESSIONS,
    portfolio_history,
    review_challengers,
    score_decisions,
    score_vol_forecasts,
    vol_accuracy,
)
from app.paper.store import PaperStore
from app.rl.data import MARKET_FEATURES, Scaler
from app.rl.policy import SizingPolicy
from app.rl.simulator import Economics
from app.schemas.fundamentals import NewsItem
from tests.agent_helpers import ScriptedLLM, make_settings
from tests.test_model_vol_outlook import garch_like_frames

US = MarketCode.US


@pytest.fixture
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    s = PaperStore(tmp_path / "paper.sqlite")
    yield s
    s.close()


def test_only_finished_sessions_are_used() -> None:
    # Thursday 2026-12-24: NYSE closes early at 13:00 New York (18:00 UTC)
    assert last_closed_session(US, datetime(2026, 12, 24, 17, tzinfo=UTC)) == date(2026, 12, 23)
    assert last_closed_session(US, datetime(2026, 12, 24, 23, tzinfo=UTC)) == date(2026, 12, 24)
    assert last_closed_session(US, datetime(2026, 12, 25, 23, tzinfo=UTC)) == date(2026, 12, 24)


def test_a_decision_earns_only_from_two_sessions_later() -> None:
    idx = pd.bdate_range("2026-01-01", periods=6)
    close = pd.Series([100, 110, 121, 121, 133.1, 133.1], index=idx, dtype=float)
    decisions = pd.DataFrame({"symbol": "A", "as_of": [str(idx[0].date())], "target": [1.0]})
    h = portfolio_history(decisions, {"A": pd.DataFrame({"close": close})}, PROFILES[US])
    assert h.index[0] == idx[2]  # the first two jumps happened before the order could be filled
    cost = PROFILES[US].round_trip_cost_bps / 2 / 1e4
    assert h["net"].tolist() == pytest.approx([0.1 - cost, 0.0, 0.1, 0.0])  # kept without new decisions


def test_recorded_rows_never_change(store: PaperStore, tmp_path: Path) -> None:
    frames = garch_like_frames(n_tickers=2, n_days=700)
    reg = ModelRegistry(tmp_path / "models")
    data = build_outlook_data(frames)
    vol = fit_vol_outlook(data.X, data.y, {"n_estimators": 10})
    reg.promote("US", "vol_outlook", reg.save("US", "vol_outlook", vol, {}, {}))
    rng = np.random.default_rng(0)
    net = [(rng.normal(size=(5, len(MARKET_FEATURES) + 2)), np.zeros(5))]
    scaler = Scaler(np.zeros(len(MARKET_FEATURES)), np.ones(len(MARKET_FEATURES)))
    version = reg.save("US", PPO, SizingPolicy([net], scaler, Economics(5, 0.04)), {}, {})
    last = [str(d.date()) for d in next(iter(frames.values())).index[-40:]]
    ensure_champion(store, reg, US, last[0])
    assert store.agents("US")[0]["version"] == version

    for day in last:
        known = {s: f.loc[:day] for s, f in frames.items()}
        assert record_decisions(store, reg, US, known, day) == 6  # 2 stocks x 3 strategies
    before = store.query("SELECT * FROM decisions")
    assert record_decisions(store, reg, US, frames, last[-1]) == 0
    assert store.query("SELECT * FROM decisions") == before

    score_decisions(store, US, frames)
    perf = store.query("SELECT strategy, COUNT(*) n FROM performance GROUP BY strategy")
    assert {r["strategy"]: r["n"] for r in perf} == {PPO: 38, "buy_and_hold": 38, "vol_target": 38}
    assert score_vol_forecasts(store, US, frames) == 2 * 19  # the last 21 days are not known yet
    assert vol_accuracy(store, US)["scored"] == 38


def fake_agent(store: PaperStore, version: str, role: str, mean: float) -> None:
    store.set_role("US", version, role, "2026-01-01")
    noise = np.random.default_rng(0).normal(0, 0.01, TRIAL_SESSIONS)
    days = pd.bdate_range("2026-01-01", periods=TRIAL_SESSIONS)
    rows = [("US", PPO, version, str(d.date()), mean + e, 1.0) for d, e in zip(days, noise, strict=True)]
    store.write("INSERT INTO performance VALUES (?, ?, ?, ?, ?, ?)", rows)


def test_only_a_better_challenger_takes_over(store: PaperStore) -> None:
    fake_agent(store, "v1", "champion", 0.001)
    fake_agent(store, "v2", "challenger", 0.0)
    fake_agent(store, "v3", "challenger", 0.002)
    assert len(review_challengers(store, US)) == 2
    assert [(a["version"], a["role"]) for a in store.agents("US")] == [("v3", "champion")]


def test_challenger_waits_for_enough_sessions(store: PaperStore) -> None:
    fake_agent(store, "v1", "champion", 0.0)
    fake_agent(store, "v2", "challenger", 0.002)
    store.write("DELETE FROM performance WHERE version = ? AND date < ?", [("v2", "2026-01-10")])
    assert review_challengers(store, US) == []


def test_headlines_are_saved_once_and_labeled(
    store: PaperStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Service:
        async def get_news(self, symbol: str, market: MarketCode) -> list[NewsItem]:
            if symbol == "BAD":
                raise RuntimeError("offline")
            return [
                NewsItem(title="AAPL beats estimates"),
                NewsItem(title="Probe opened on AAPL"),
                NewsItem(title="Nvidia leads the chip rally"),
            ]

        async def get_fundamentals(self, symbol: str, market: MarketCode) -> None:
            return None

    async def llm(settings: object) -> ScriptedLLM:
        return ScriptedLLM({})

    async def both(settings: object, main: object) -> list[ScriptedLLM]:
        a = ScriptedLLM({"HeadlineLabels": [{"labels": ["positive", "negative"]}]})
        b = ScriptedLLM({"HeadlineLabels": [{"labels": ["positive", "neutral"]}]})
        b.name = "second"
        return [a, b]

    monkeypatch.setattr(news, "build_llm", llm)
    monkeypatch.setattr(news, "build_sentiment_llms", both)
    save = news.save_headlines(store, Service(), US, ["AAPL", "BAD"])  # type: ignore[arg-type]
    assert asyncio.run(save) == (2, 1)
    save = news.save_headlines(store, Service(), US, ["AAPL"])  # type: ignore[arg-type]
    assert asyncio.run(save) == (0, 0)
    settings = make_settings(tmp_path)
    assert asyncio.run(news.label_new_headlines(store, settings, ["US"])) == 2
    assert asyncio.run(news.label_new_headlines(store, settings, ["US"])) == 0
    scores = {r["title"]: r["score"] for r in store.query("SELECT title, score FROM headlines")}
    assert scores == {"AAPL beats estimates": 1.0, "Probe opened on AAPL": -0.5}


def test_index_lists_are_large_and_leave_out_bad_data() -> None:
    us, india = index_universe(US), index_universe(MarketCode.IN)
    assert len(us) > 400 and "AAPL" in us
    assert len(india) > 300 and "RELIANCE.NS" in india
    assert not {"VEDL.NS", "TRENT.NS", "CONCOR.NS"} & set(india)


def test_track_record_endpoint(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.paper.store import open_store

    settings = make_settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        empty = client.get("/api/paper/US").json()
        assert empty["strategies"] == [] and empty["volatility"]["accuracy"] is None
        store = open_store(settings)
        fake_agent(store, "v1", "champion", 0.001)
        store.write("DELETE FROM performance WHERE date > ?", [("2026-01-15",)])
        store.write("INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [("US", "2026-01-01", "AAPL", PPO, "v1", 1.0, "now")])  # fmt: skip
        store.close()
        body = client.get("/api/paper/US").json()
    assert body["stocks"] == 1 and body["agents"][0]["role"] == "champion"
    (ppo,) = body["strategies"]
    assert len(ppo["equity"]) == len(body["dates"]) == 11 and ppo["sharpe"] is None
