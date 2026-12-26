import json
import logging
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("hyperopt")

from app.data.markets import PROFILES, MarketCode
from app.rl.data import Scaler
from app.rl.evaluation import portfolio_returns, sharpe
from app.rl.folds import Fold
from app.rl.policy import SizingPolicy
from app.rl.simulator import Economics
from app.rl.train import DEFAULT_PARAMS, training_rows
from app.rl.tune import PLANS, Journal, Plan, Stage, save_result, search
from tests.test_rl_sizing import fake_rows, random_policy

LOG = logging.getLogger("test")
STAGES = (Stage(60, 0.1, (0,)), Stage(10, 0.5, (1,)), Stage(3, 1.0, (2, 3)))
PLAN = Plan(STAGES, random_trials=15)


@pytest.mark.parametrize("listed_later", [False, True])
def test_fast_score_matches_the_backtest(tmp_path: Path, listed_later: bool) -> None:
    rows = fake_rows(n=700, tickers=3)
    dates = rows.index.get_level_values("date")
    days = dates.unique()
    if listed_later:
        rows = rows[(rows.index.get_level_values("ticker") != "T1") | (dates >= days[450])]
        dates = rows.index.get_level_values("date")
    start, end = days[400], days[650]
    profile = PROFILES[MarketCode.US]
    econ = Economics(profile.round_trip_cost_bps, profile.risk_free_fallback)
    Fold.build(rows, start, end, econ).save(tmp_path)
    fold = Fold.load(tmp_path)

    train = training_rows(rows, start)
    assert len(fold.returns) == len(train) and fold.sizes.sum() == len(train)
    networks = random_policy(rows, n=2).networks
    test = rows[(dates >= start) & (dates < end)]
    members = SizingPolicy(networks, Scaler.fit(train), econ).member_positions(test)
    closes = {
        t: pd.DataFrame({"close": 100 * (1 + g["next_return"]).cumprod().shift(1, fill_value=1.0)})
        for t, g in ((t, g.droplevel("ticker")) for t, g in rows.groupby(level="ticker"))
    }
    for i, network in enumerate(networks):
        daily = portfolio_returns(members[i], closes, profile)
        assert fold.score(network) == pytest.approx((sharpe(daily, profile), daily["position"].mean()))


def fake_submit(calls: list[tuple[float, tuple[int, ...]]]) -> Any:
    """Pretend training: the score only depends on how close the learning rate is to 1e-3."""

    def submit(params: dict[str, Any], share: float, seeds: Any) -> Future[dict[str, Any]]:
        calls.append((share, tuple(seeds)))
        future: Future[dict[str, Any]] = Future()
        if params["depth"] == 3:
            future.set_result({"error": "ValueError: bad", "seconds": 0.0})
        else:
            score = -abs(float(np.log10(params["learning_rate"])) + 3)
            future.set_result({"score": score, "sharpe": {"early": [score]}, "invested": 1.0, "seconds": 0.0})
        return future

    return submit


def test_search_promotes_the_best_trials_and_keeps_the_defaults_in(tmp_path: Path) -> None:
    calls: list[tuple[float, tuple[int, ...]]] = []
    journal = Journal(tmp_path / "trials.jsonl")
    winner = search(fake_submit(calls), journal, LOG, PLAN, at_once=3)
    assert [calls.count((s.share_of_steps, s.seeds)) for s in STAGES] == [60, 11, 4]  # +1: the defaults
    assert winner == journal.best(3, 1)[0]["params"]
    assert abs(np.log10(winner["learning_rate"]) + 3) < 0.1
    promoted = {r["id"] for r in journal.of(2)} - {0}
    assert promoted <= {r["id"] for r in journal.best(1, 10)}
    assert all(r["params"] == DEFAULT_PARAMS for r in journal.results if r["id"] == 0)
    later = [r["score"] for r in journal.of(1)[30:] if "score" in r]
    first = [r["score"] for r in journal.of(1)[:15] if "score" in r]
    assert np.mean(later) > np.mean(first)  # hyperopt learned from the results


def test_stopped_search_continues_without_repeating_trials(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    search(fake_submit([]), Journal(path), LOG, PLAN, at_once=1)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:40]) + '\n{"stage": 1, "id"')  # stopped while writing a line
    calls: list[tuple[float, tuple[int, ...]]] = []
    journal = Journal(path)
    search(fake_submit(calls), journal, LOG, PLAN, at_once=1)
    assert len(calls) == 20 + 11 + 4
    assert sorted(r["id"] for r in journal.of(1)) == list(range(60))
    assert [json.loads(line) for line in path.read_text().splitlines()] == journal.results


def test_short_plan_is_the_original_search() -> None:
    short = PLANS["short"]
    assert [(s.trials, s.share_of_steps) for s in short.stages] == [
        (10_000, 0.1),
        (1_000, 0.3),
        (100, 1.0),
        (10, 1.0),
    ]
    assert short.space.keys() == PLANS["full"].space.keys() == DEFAULT_PARAMS.keys()
    assert short.space["steps"].lo == 200_000 and PLANS["full"].space["steps"].lo == 1_000_000
    assert (short.min_invested, PLANS["full"].min_invested) == (0.4, 0.6)


def test_a_worse_run_does_not_replace_adopted_settings(tmp_path: Path) -> None:
    def result(adopted: bool, sharpe: float) -> dict[str, Any]:
        strategies = {"strategies": {"ppo_sizing": {"sharpe": sharpe}}}
        return {"adopted": adopted, "final_test": {"tuned": strategies}}

    path = tmp_path / "IN.json"
    assert save_result(path, result(False, 0.9))
    assert save_result(path, result(True, 0.5))
    assert not save_result(path, result(False, 0.8))
    assert not save_result(path, result(True, 0.4))
    assert json.loads(path.read_text()) == result(True, 0.5)
    assert save_result(path, result(True, 0.6))
