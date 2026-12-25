import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.backtest.engine import run_backtest
from app.data.markets import PROFILES, MarketCode
from app.rl.data import MARKET_FEATURES, Scaler, out_of_sample_vol_outlook, sizing_rows
from app.rl.evaluation import PPO, compare, ppo_gate
from app.rl.policy import SizingPolicy
from app.rl.simulator import POSITIONS, Accounts, Economics
from app.rl.train import DEFAULT_PARAMS, load_ppo_params, ppo_params_path, training_rows
from tests.test_model_vol_outlook import garch_like_frames

ECON = Economics(round_trip_cost_bps=10, risk_free=0.0, risk_aversion=0.0, reward_scale=1.0)

SMALL = {"n_estimators": 40, "n_jobs": 2}


def random_policy(rows: pd.DataFrame, n: int = 2, econ: Economics = ECON) -> SizingPolicy:
    rng = np.random.default_rng(0)
    size = len(MARKET_FEATURES) + 2
    nets = [
        [(rng.normal(size=(8, size)), np.zeros(8)), (rng.normal(size=(len(POSITIONS), 8)), np.zeros(5))]
        for _ in range(n)
    ]
    return SizingPolicy(nets, Scaler.fit(rows), econ)


def fake_rows(n: int = 600, tickers: int = 2, seed: int = 0) -> pd.DataFrame:
    """`mom_21` tells whether the next day is good or bad; everything else is noise."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(tickers):
        x = pd.DataFrame(rng.normal(size=(n, len(MARKET_FEATURES))), columns=MARKET_FEATURES)
        state = np.sign(np.sin(np.arange(n) / 15 + i))
        x["mom_21"] = state
        x["next_return"] = 0.004 * state + rng.normal(0, 0.01, n)
        dates = pd.bdate_range("2018-01-01", periods=n)
        x.index = pd.MultiIndex.from_arrays([[f"T{i}"] * n, dates], names=["ticker", "date"])
        parts.append(x)
    return pd.concat(parts)


def test_simulator_matches_the_backtest_engine() -> None:
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.02, 200)
    targets = rng.choice(POSITIONS, 200)
    accounts = Accounts(1, ECON)
    rewards = [accounts.step(targets[t : t + 1], returns[t : t + 1])[0] for t in range(200)]
    dates = pd.bdate_range("2024-01-01", periods=201)
    close = pd.Series(100 * np.cumprod(np.concatenate([[1.0], 1 + returns])), index=dates)
    engine = run_backtest(close, pd.Series(np.append(targets, 0.0), index=dates), 10)
    np.testing.assert_allclose(engine.returns.to_numpy()[1:], rewards, atol=1e-12)
    assert accounts.equity[0] == pytest.approx(engine.equity.iloc[-1])


def test_volatility_input_never_uses_later_data() -> None:
    frames = garch_like_frames(n_tickers=2, n_days=1000)
    p, blocks = out_of_sample_vol_outlook(frames, blocks=3, test_fraction=0.5, params=SMALL)
    cut = blocks[1][10]
    changed = {}
    for t, f in frames.items():  # rewrite everything after `cut`
        g = f.copy()
        later = g.index > cut
        g.loc[later] = g.loc[later].sample(frac=1, random_state=0).to_numpy()
        changed[t] = g
    q, _ = out_of_sample_vol_outlook(changed, blocks=3, test_fraction=0.5, params=SMALL)
    before = p.index.get_level_values("date") <= cut
    pd.testing.assert_series_equal(p[before], q[before])
    assert p.index.get_level_values("date").max() == next(iter(frames.values())).index[-1]


def test_training_rows_stop_before_the_test_year_earns_anything() -> None:
    rows = fake_rows()
    dates = rows.index.get_level_values("date").unique()
    last = training_rows(rows, dates[300]).index.get_level_values("date").max()
    assert last == dates[298]  # its next return is realized on dates[299], before the test starts
    assert training_rows(rows, None) is rows


def test_policy_does_not_look_ahead() -> None:
    rows = fake_rows()
    policy = random_policy(rows)
    first = policy.member_positions(rows)
    changed = rows.copy()
    late = changed.index.get_level_values("date") > rows.index.get_level_values("date").unique()[400]
    changed.loc[late] *= -3
    second = policy.member_positions(changed)
    pd.testing.assert_frame_equal(first[~late], second[~late])
    assert first.isin(POSITIONS).all().all()


def test_compare_reports_every_strategy_and_seed() -> None:
    frames = garch_like_frames(n_tickers=2, n_days=1000)
    p, blocks = out_of_sample_vol_outlook(frames, blocks=3, test_fraction=0.5, params=SMALL)
    rows = sizing_rows(frames, p)
    members = random_policy(rows).member_positions(rows)
    m = compare(members.mean(axis=1), members, frames, blocks, PROFILES[MarketCode.US])
    assert set(m["strategies"]) == {PPO, "buy_and_hold", "vol_target"} and len(m["seed_sharpes"]) == 2
    assert all(len(s["sharpe_by_period"]) == 3 for s in m["strategies"].values())
    assert m["strategies"]["buy_and_hold"]["exposure"] > 0.99


def metrics(ppo: float, years: list[float], seeds: list[float]) -> dict:  # type: ignore[type-arg]
    base = {"sharpe": 0.5, "sharpe_by_period": [0.5, 0.5, 0.5]}
    strategies = {
        PPO: {"sharpe": ppo, "sharpe_by_period": years},
        "buy_and_hold": base,
        "vol_target": base,
    }
    return {"strategies": strategies, "seed_sharpes": seeds}


@pytest.mark.parametrize(
    ("m", "ok"),
    [
        (metrics(0.8, [0.9, 0.8, 0.2], [0.7, 0.8, 0.6, 0.9, 0.4]), True),
        (metrics(0.4, [0.9, 0.8, 0.2], [0.7] * 5), False),  # loses overall
        (metrics(0.8, [2.0, 0.1, 0.2], [0.7] * 5), False),  # one lucky year
        (metrics(0.8, [0.9, 0.8, 0.2], [2.0, 2.0, 0.1, 0.1, 0.1]), False),  # lucky seeds
    ],
)
def test_gate(m: dict, ok: bool) -> None:  # type: ignore[type-arg]
    assert ppo_gate(m)[0] is ok


def test_ppo_learns_a_planted_pattern_and_the_numpy_copy_matches() -> None:
    pytest.importorskip("stable_baselines3")
    from app.rl.ppo import train_network

    rows = fake_rows(n=800, tickers=3)
    econ = Economics(round_trip_cost_bps=5, risk_free=0.0)
    scaler = Scaler.fit(rows)
    net = train_network(rows, scaler, econ, seed=0, params=DEFAULT_PARAMS | {"steps": 120_000})
    test = fake_rows(n=400, tickers=1, seed=9)
    held = SizingPolicy([net], scaler, econ).positions(test)
    good = test["mom_21"] > 0
    assert held[good].mean() > 0.7 and held[~good].mean() < 0.3


def test_stocks_with_different_histories_do_not_affect_each_other() -> None:
    rows = fake_rows(n=300, tickers=3)
    dates = rows.index.get_level_values("date")
    late = dates >= dates.unique()[120]
    rows = rows[(rows.index.get_level_values("ticker") != "T1") | late]  # T1 listed later
    policy = random_policy(rows)
    together = policy.member_positions(rows)
    pd.testing.assert_index_equal(together.index, rows.index)
    for ticker in ("T0", "T1", "T2"):
        alone = policy.member_positions(rows.xs(ticker, level="ticker", drop_level=False))
        pd.testing.assert_frame_equal(together.loc[[ticker]], alone)


def test_tuned_params_are_used_only_when_adopted(tmp_path: Path) -> None:
    assert load_ppo_params(tmp_path, "US") == DEFAULT_PARAMS
    path = ppo_params_path(tmp_path, "US")
    path.write_text(json.dumps({"adopted": False, "params": {"width": 8}}))
    assert load_ppo_params(tmp_path, "US") == DEFAULT_PARAMS
    path.write_text(json.dumps({"adopted": True, "params": {"width": 8}}))
    assert load_ppo_params(tmp_path, "US") == {**DEFAULT_PARAMS, "width": 8}


def test_search_covers_exactly_the_training_params() -> None:
    pytest.importorskip("hyperopt")
    from app.rl.tune import SPACE

    assert set(SPACE) == set(DEFAULT_PARAMS)
