"""The portfolio agent: starts from the rule, never looks ahead, and keeps the risk limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.agents.tools import RISK_PARAMS
from app.allocator.live import ALLOCATOR, agent_rankings
from app.allocator.panel import (
    ACTIONS,
    MARKET_STATE,
    MAX_CASH_CUT,
    OBSERVATIONS,
    RISKS,
    SIGNALS,
    build_panel,
    portfolio,
    scores,
)
from app.allocator.policy import AllocatorPolicy, StateScaler
from app.allocator.train import agent_chooser, confidence, folds, gate
from app.data.markets import PROFILES, MarketCode
from app.models.registry import ModelRegistry
from app.portfolio.backtest import picker, simulate
from app.portfolio.picker import RULES, SECTOR_SHARE, STOCKS

DAYS, N = 700, 60


@pytest.fixture(scope="module")
def close() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    market = rng.normal(0.0004, 0.008, (DAYS, 1))
    own = rng.normal(0.0002, 1, (DAYS, N)) * rng.uniform(0.008, 0.03, N)
    prices = 100 * np.exp(np.cumsum(market + own, axis=0))
    frame = pd.DataFrame(
        prices, index=pd.bdate_range("2020-01-01", periods=DAYS), columns=[f"S{i}" for i in range(N)]
    )
    frame.iloc[:400, 0] = np.nan  # listed late
    return frame


SECTORS = {f"S{i}": f"sector {i % 6}" for i in range(N)}


@pytest.mark.parametrize("risk", RISKS)
def test_no_adjustment_is_exactly_the_rule(close: pd.DataFrame, risk: str) -> None:
    profile = PROFILES[MarketCode.US]
    mine = simulate(close, profile, agent_chooser(build_panel(close, SECTORS), [], risk))
    rule = simulate(close, profile, picker(RULES["momentum"], SECTORS, risk))
    pd.testing.assert_series_equal(mine, rule, atol=1e-10, rtol=0)


def test_later_prices_do_not_change_what_the_agent_sees(close: pd.DataFrame) -> None:
    t = 500
    full, cut = build_panel(close, SECTORS), build_panel(close.iloc[: t + 1], SECTORS)
    np.testing.assert_allclose(full.signals[t], cut.signals[t])
    np.testing.assert_allclose(full.state[t], cut.state[t])
    np.testing.assert_array_equal(full.valid[t], cut.valid[t])


@pytest.mark.parametrize("risk", RISKS)
def test_any_action_keeps_the_limits(close: pd.DataFrame, risk: str) -> None:
    panel, rng = build_panel(close, SECTORS), np.random.default_rng(2)
    for _ in range(30):
        t = int(rng.integers(300, DAYS))
        w = portfolio(panel, t, rng.uniform(-3, 3, ACTIONS), risk)
        assert 0 < w.sum() <= 1 + 1e-9
        assert w.min() >= 0 and w.max() <= RISK_PARAMS[risk].max_position + 1e-9
        assert np.bincount(panel.sectors[w > 0]).max() <= max(1, int(STOCKS[risk] * SECTOR_SHARE))
        assert not w[~panel.valid[t]].any()


def test_cash_action_only_lowers_the_amount_invested(close: pd.DataFrame) -> None:
    panel = build_panel(close, SECTORS)
    rule, careful, eager = (np.zeros(ACTIONS) for _ in range(3))
    careful[-1], eager[-1] = -1, 1
    base = portfolio(panel, 600, rule, "moderate")
    np.testing.assert_allclose(portfolio(panel, 600, careful, "moderate"), base * (1 - MAX_CASH_CUT))
    np.testing.assert_allclose(portfolio(panel, 600, eager, "moderate"), base)


def test_policy_action_is_the_average_of_its_networks() -> None:
    nets = [[(np.zeros((ACTIONS, OBSERVATIONS)), np.full(ACTIONS, b))] for b in (0.2, 0.6, 5.0)]
    scaler = StateScaler(np.zeros(len(MARKET_STATE)), np.ones(len(MARKET_STATE)))
    action = AllocatorPolicy(nets, scaler).act(np.full(len(MARKET_STATE), np.nan), "aggressive")
    np.testing.assert_allclose(action, 0.6)  # (0.2 + 0.6 + 1.0) / 3


def test_folds_are_consecutive_and_end_today() -> None:
    plan = folds(2500, 4)
    assert plan[-1].stop == 2500
    assert all(a.stop == b.start for a, b in zip(plan, plan[1:], strict=False))
    with pytest.raises(ValueError):
        folds(1000, 6)


def test_gate_needs_a_clear_and_steady_lead() -> None:
    rival = {"sharpe": 1.0, "years": [1.0, 1.0, 1.0]}
    rivals = {k: rival for k in ("rule", "equal_weight", "index")}
    good = {"agent": {"sharpe": 1.2, "years": [1.1, 1.1, 0.5]}, **rivals}
    copies = [1.1, 1.1, 1.1, 1.1, 0.9]
    assert gate(good, 0.95, copies)[0]
    assert not gate(good, 0.85, copies)[0]
    assert not gate(good, 0.95, [1.1, 1.1, 1.1, 0.9, 0.9])[0]
    assert not gate({"agent": {"sharpe": 1.2, "years": [3.0, 0.9, 0.9]}, **rivals}, 0.95, copies)[0]
    assert not gate({"agent": {"sharpe": 0.9, "years": [1.1, 1.1, 1.1]}, **rivals}, 0.95, copies)[0]


def test_confidence_tells_a_real_lead_from_a_tiny_one() -> None:
    rng = np.random.default_rng(4)
    base = pd.Series(rng.normal(0.0004, 0.01, 1500))
    assert confidence(base + 0.0005, base) > 0.99
    assert 0.2 < confidence(base + rng.normal(0, 0.003, 1500), base) < 0.9


def test_training_reward_matches_the_backtest_and_starts_at_zero(close: pd.DataFrame) -> None:
    pytest.importorskip("stable_baselines3")
    from app.allocator.ppo import LAG, AllocatorEnv, Book

    panel, profile = build_panel(close, SECTORS), PROFILES[MarketCode.US]
    env = AllocatorEnv(panel, 300, DAYS - 2, profile, 0)
    env.reset()
    env.step_async(np.zeros((env.num_envs, ACTIONS)))
    assert not env.step_wait()[1].any()

    hold = 21
    target = portfolio(panel, 400, np.zeros(ACTIONS), "moderate")
    one_side, cash = profile.round_trip_cost_bps / 2 / 10_000, profile.risk_free_fallback / 252
    daily = Book(N).hold(panel, 400, target, one_side, cash, hold)
    held = close.iloc[400 + LAG : 400 + LAG + hold + 1]
    grown = (held.iloc[-1] / held.iloc[0]).fillna(1.0).to_numpy() @ target
    expected = grown + (1 - target.sum()) * (1 + cash) ** hold
    paid = np.prod(1 + daily) / (1 + daily[0]) * (1 + daily[0] + target.sum() * one_side)
    assert paid == pytest.approx(expected)


def test_agent_learns_an_obvious_pattern() -> None:
    """Stocks that just fell bounce back: the agent should learn to lean on that signal."""
    pytest.importorskip("stable_baselines3")
    from app.allocator.ppo import train_network
    from app.allocator.train import DEFAULT_PARAMS

    rng = np.random.default_rng(3)
    days, stocks = 1300, 40
    log_price = np.zeros((days, stocks))
    for t in range(1, days):
        drop = log_price[t - 1] - log_price[max(t - 22, 0)]
        log_price[t] = log_price[t - 1] - 0.04 * drop + rng.normal(0.0003, 0.012, stocks)
    prices = pd.DataFrame(np.exp(log_price), index=pd.bdate_range("2018-01-01", periods=days)).add_prefix("S")
    panel = build_panel(prices, {})
    params = {**DEFAULT_PARAMS, "steps": 30_000, "learning_rate": 2e-3}
    net = train_network(panel, 300, days, PROFILES[MarketCode.US], 0, params)
    policy = AllocatorPolicy([net], StateScaler.fit(panel.state[300:]))
    actions = np.array([policy.act(panel.state[t], "moderate") for t in range(400, days, 50)])
    average = dict(zip(SIGNALS, actions.mean(axis=0), strict=False))
    assert max(average, key=average.__getitem__) == "reversal_1m"
    assert average["reversal_1m"] > 0.3
    assert average["near_high"] < -0.2  # the opposite of the pattern


def test_only_passed_risk_levels_reach_the_site(close: pd.DataFrame, tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    assert agent_rankings(registry, "US", close, SECTORS, 30) == {}
    net = [(np.zeros((ACTIONS, OBSERVATIONS)), np.array([0, 0, 0, 1.0, 0, 0, -0.5]))]
    policy = AllocatorPolicy([net], StateScaler(np.zeros(len(MARKET_STATE)), np.ones(len(MARKET_STATE))))
    metrics = {"risks": {r: {"passed": r == "moderate"} for r in RISKS}}
    version = registry.save("US", ALLOCATOR, policy, metrics, {"params": {"every": "M"}})
    assert agent_rankings(registry, "US", close, SECTORS, 30) == {}  # saved, not promoted
    registry.promote("US", ALLOCATOR, version)
    found = agent_rankings(registry, "US", close, SECTORS, 30)
    assert list(found) == ["moderate"]
    assert found["moderate"]["invested"] == pytest.approx(1 - 0.5 * MAX_CASH_CUT)
    panel = build_panel(close, SECTORS)
    ranked = scores(panel, DAYS - 1, np.array([0, 0, 0, 1.0, 0, 0, -0.5]))
    assert found["moderate"]["symbols"][0] == panel.symbols[int(np.argmax(ranked))]
    assert len(found["moderate"]["symbols"]) == 30
