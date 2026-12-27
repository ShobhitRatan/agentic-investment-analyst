from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.agents.llm import LLM
from app.data.markets import PROFILES, MarketCode
from app.main import create_app
from app.paper.store import open_store
from app.portfolio.backtest import everything, picker, simulate
from app.portfolio.build import backtest_results, ranking
from app.portfolio.picker import RULES, STOCKS, capped, pick, saved_picks, size, stock_measures

from .agent_helpers import make_market_service, make_settings

US = MarketCode.US


@pytest.fixture(scope="module")
def close() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    days = pd.bdate_range(end="2024-06-28", periods=700)
    drift, vol = np.linspace(0, 0.001, 80), np.linspace(0.02, 0.008, 80)
    returns = rng.normal(drift, vol, (700, 80)) + rng.normal(0, 0.008, (700, 1))
    return pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), days, [f"S{i}" for i in range(80)])


def sectors() -> dict[str, str]:
    return {f"S{i}": f"sector {i % 6}" for i in range(80)}


def test_weights_respect_the_limits(close: pd.DataFrame) -> None:
    w = capped(pd.Series([10.0, 1, 1, 1]), 0.4)
    assert w.tolist() == pytest.approx([0.4, 0.2, 0.2, 0.2])
    assert capped(pd.Series([3.0, 1.0]), 0.2).tolist() == [0.2, 0.2]  # the rest is cash
    returns = close.pct_change()
    for risk, cap, target in (("conservative", 0.05, 0.10), ("aggressive", 0.20, 0.25)):
        got = size(returns, list(close.columns[: STOCKS[risk]]), risk)
        assert got.stocks.max() <= cap + 1e-9 and got.volatility <= target + 1e-9
        assert got.stocks.sum() + got.cash == pytest.approx(1)


def test_picks_are_spread_over_sectors() -> None:
    scores = pd.Series({f"S{i}": float(-i) for i in range(80)})
    one_sector = {f"S{i}": "tech" if i < 40 else f"other {i}" for i in range(80)}
    chosen = pick(scores, one_sector, 10)
    assert len(chosen) == 10 and chosen[:4] == ["S0", "S1", "S2", "S40"]


def test_the_backtest_cannot_see_the_future(close: pd.DataFrame) -> None:
    choose = picker(RULES["momentum"], sectors(), "moderate")
    whole = simulate(close, PROFILES[US], choose)
    changed = close.copy()
    changed.iloc[600:] *= np.linspace(1, 3, 100)[:, None] * np.linspace(0.5, 2, 80)
    again = simulate(changed, PROFILES[US], choose)
    pd.testing.assert_series_equal(whole[: close.index[599]], again[: close.index[599]])
    assert len(stock_measures(close.iloc[:200])) == 0


def test_holding_everything_earns_the_average_minus_costs() -> None:
    days = pd.bdate_range("2020-01-01", periods=400)
    grow = 1.001 ** np.arange(400)
    wiggle = 1 + 1e-6 * (np.arange(400) % 2)
    flat = pd.DataFrame({"A": 100 * grow * wiggle, "B": 50 * grow * wiggle}, days)
    r = simulate(flat, PROFILES[US], everything)
    assert r.iloc[1:].mean() == pytest.approx(0.001, abs=1e-5)
    assert r.iloc[0] == pytest.approx(0.001 - PROFILES[US].round_trip_cost_bps / 20_000, abs=1e-5)


def test_portfolio_endpoint(tmp_path: Path, close: pd.DataFrame) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings, make_market_service(settings), LLM(None, "none"))
    with TestClient(app) as client:
        empty = client.get("/api/portfolio/US").json()
        assert empty["as_of"] is None and empty["holdings"] == [] and empty["cash"] == 1

        store = open_store(settings)
        recent = close.copy()
        recent.index = pd.bdate_range(end="2026-12-03", periods=len(close))
        store.save_ranking("US", "2026-12-03", ranking(recent, sectors()))
        results = backtest_results(close, close.mean(axis=1), PROFILES[US], sectors())
        store.save_portfolio_test("US", results)
        store.close()

        for risk, count in STOCKS.items():
            body = client.get("/api/portfolio/US", params={"risk_profile": risk}).json()
            assert len(body["holdings"]) == count and body["as_of"] == "2026-12-03"
            assert sum(h["weight"] for h in body["holdings"]) + body["cash"] == pytest.approx(1)
            assert max(h["weight"] for h in body["holdings"]) <= body["max_position"] + 1e-9
            assert [s["key"] for s in body["backtest"]["series"]] == ["portfolio", "equal_weight", "index"]

        first = body["holdings"][0]["symbol"]
        body = client.get(
            "/api/portfolio/US",
            params={"risk_profile": "aggressive", "remove": first, "add": ["AAPL", "ZZZZ", "RELIANCE.NS"]},
        ).json()
        symbols = [h["symbol"] for h in body["holdings"]]
        assert first not in symbols and len(symbols) == 11  # replaced, plus the added stock
        (apple,) = [h for h in body["holdings"] if h["added"]]
        assert "Apple" in apple["name"]
        assert apple["symbol"] == "AAPL" and 0 < apple["weight"] <= 0.2 and apple["rank"] is None
        assert body["problems"]["ZZZZ"] == "not found" and "RELIANCE.NS" in body["problems"]
        params = {"add": "AAPL", "remove": "AAPL"}
        body = client.get("/api/portfolio/US", params=params).json()
        assert "AAPL" not in [h["symbol"] for h in body["holdings"]]


def test_portfolio_comes_from_the_agent_where_it_passed(tmp_path: Path, close: pd.DataFrame) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings, make_market_service(settings), LLM(None, "none"))
    recent = close.copy()
    recent.index = pd.bdate_range(end="2026-12-03", periods=len(close))
    worst = list(stock_measures(recent)["momentum"].sort_values().index[:40])  # none would be the rule's pick
    agent = {"moderate": {"version": "v1", "symbols": worst, "invested": 0.5, "tilts": {}}}
    plain, learned = ranking(recent, sectors()), ranking(recent, sectors(), agent)
    with TestClient(app) as client:
        store = open_store(settings)
        store.save_ranking("US", "2026-12-02", plain)
        before = {r: client.get("/api/portfolio/US", params={"risk_profile": r}).json() for r in STOCKS}
        store.save_ranking("US", "2026-12-03", learned)
        store.close()
        after = {r: client.get("/api/portfolio/US", params={"risk_profile": r}).json() for r in STOCKS}
    assert after["moderate"]["method"] == "agent" and after["moderate"]["cash"] >= 0.5
    held = [h["symbol"] for h in after["moderate"]["holdings"]]
    assert len(held) == STOCKS["moderate"] and set(held) <= set(worst)
    assert set(held) == set(saved_picks(learned, "moderate"))
    for risk in ("conservative", "aggressive"):  # still the rule, unchanged by the agent's extra candidates
        assert after[risk]["method"] == "rules"
        assert after[risk]["holdings"] == before[risk]["holdings"]


def test_backtest_shows_the_agent_from_its_first_test_day(close: pd.DataFrame) -> None:
    index = close.mean(axis=1)
    rule = backtest_results(close, index, PROFILES[US], sectors())
    days = close.index[close.index >= "2024-01-02"]
    agent = pd.DataFrame({"moderate": 0.001}, index=days)
    mixed = backtest_results(close, index, PROFILES[US], sectors(), agent)
    assert mixed["unseen"]["aggressive"] == rule["unseen"]["aggressive"]
    assert mixed["earlier"] == rule["earlier"]
    assert mixed["unseen"]["moderate"]["cagr"] != rule["unseen"]["moderate"]["cagr"]
