import logging
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("hyperopt")

from app.rl.refine import FINAL_SEEDS, Evidence, encode, rank, refine, region, round_seeds
from app.rl.train import DEFAULT_PARAMS
from app.rl.tune import SPACE, Journal, Suggester

LOG = logging.getLogger("test")


def error(params: dict[str, Any]) -> float:
    return abs(float(np.log10(params["learning_rate"])) + 3)


def fake_submit(calls: list[tuple[int, ...]]) -> Any:
    """Pretend training: the best learning rate is 1e-3, and each seed adds noise."""

    def submit(params: dict[str, Any], share: float, seeds: Any) -> Future[dict[str, Any]]:
        assert share == 1.0
        calls.append(tuple(seeds))
        rng = np.random.default_rng([*seeds, params["steps"]])
        scores = [float(1 - error(params) + rng.normal(0, 0.1)) for _ in seeds]
        future: Future[dict[str, Any]] = Future()
        future.set_result(
            {"score": float(np.mean(scores)), "sharpe": {"early": scores}, "invested": 1.0, "seconds": 0.0}
        )
        return future

    return submit


def earlier_trials(n: int = 80) -> list[dict[str, Any]]:
    suggester = Suggester(SPACE, random_trials=n)
    submit = fake_submit([])
    settings = [suggester.next(seed)[0] for seed in range(n)]
    return [
        {"stage": 1, "id": i, "params": p, **submit(p, 1.0, (0,)).result()} for i, p in enumerate(settings)
    ]


def test_a_score_from_many_seeds_outranks_one_lucky_seed() -> None:
    def trial(steps: int, scores: list[float]) -> dict[str, Any]:
        return {"params": {"steps": steps}, "score": float(np.mean(scores)), "sharpe": {"early": scores}}

    results = [trial(9, [0.9])] * 3 + [trial(1, [1.2]), trial(2, [1.1]), trial(2, [1.1] * 8)]
    ranked = rank([*results, {"params": {"steps": 5}, "error": "bad"}])
    assert [(e.params["steps"], e.seeds) for e in ranked] == [(2, 9), (1, 1), (9, 3)]


def test_encoded_settings_match_hyperopts_own_values() -> None:
    params, values = Suggester(SPACE, random_trials=5).next(seed=1)
    encoded = encode(SPACE, params)
    assert encoded is not None
    # Integer settings were rounded, so they only match approximately.
    assert all(encoded[k] == pytest.approx(values[k], abs=0.51) for k in SPACE)
    assert encode(SPACE, DEFAULT_PARAMS) is None  # 500,000 steps is below the range


def test_the_region_covers_the_leading_settings() -> None:
    common = DEFAULT_PARAMS | {"steps": 1_500_000, "n_steps": 64, "width": 32}
    odd = common | {"n_steps": 512, "width": 128}
    ranked = [Evidence(common, 1.1, 3), Evidence(odd, 1.0, 11), *[Evidence(common, 0.9, 1)] * 40]
    space = region(ranked)
    assert space["n_steps"].choices == (64, 512)
    assert encode(space, odd) is not None and encode(space, common) is not None
    assert space["width"].lo > SPACE["width"].lo and space["steps"].hi < SPACE["steps"].hi


def test_rounds_use_new_seeds_and_improve(tmp_path: Path) -> None:
    calls: list[tuple[int, ...]] = []
    earlier = earlier_trials()
    journal = Journal(tmp_path / "refine.jsonl")
    winner = refine(fake_submit(calls), earlier, journal, LOG, rounds=3, trials=30, at_once=3)
    assert [calls.count(round_seeds(n)) for n in (1, 2, 3)] == [30, 30, 30]
    assert calls.count(FINAL_SEEDS) == 21
    used = [s for n in (1, 2, 3) for s in round_seeds(n)] + list(FINAL_SEEDS)
    assert len(used) == len(set(used)) and not set(used) & {0, 1, 2, *range(10, 18)}
    assert [r["params"] for r in journal.of(4) if r["id"] == 0] == [DEFAULT_PARAMS]
    typical = [np.mean([error(r["params"]) for r in rs]) for rs in (earlier, journal.of(1), journal.of(3))]
    assert typical[2] < typical[0] / 2 and typical[1] < typical[0]
    assert error(winner) < 0.15


def test_stopped_refinement_continues(tmp_path: Path) -> None:
    path = tmp_path / "refine.jsonl"
    earlier = earlier_trials(40)
    refine(fake_submit([]), earlier, Journal(path), LOG, rounds=2, trials=10, at_once=1)
    whole = path.read_text()
    path.write_text("".join(whole.splitlines(keepends=True)[:14]))
    calls: list[tuple[int, ...]] = []
    refine(fake_submit(calls), earlier, Journal(path), LOG, rounds=2, trials=10, at_once=1)
    assert len(calls) == 6 + 21
    assert path.read_text() == whole
