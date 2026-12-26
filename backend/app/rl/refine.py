"""Refine PPO settings over several rounds, starting from a finished app.rl.tune run.

    python -m app.rl.refine --market US --from 20261226T011138
    python -m app.rl.refine --market US --resume 20261227T120000

Each round narrows the search to the region of the best settings so far, runs the leading ones again
and lets hyperopt pick new ones, learning from every earlier full-length trial. All trials train at
full length. One seed moves a score by about 0.1, more than most settings do, so:

  - every trial is scored on three seeds, and each round uses new ones;
  - settings are ranked on all their seeds together, and a score from few seeds is pulled toward the
    typical score, so one lucky seed cannot lead the search.

The best 20 (and the defaults) then run on eight seeds nothing has used, and the winner is compared
with the defaults on the final test, as in app.rl.tune. Every run looks at the same final test, so the
more runs there are, the less a narrow win on it proves.

`--from` must be a run of the "full" plan: trials of the "short" plan are not comparable.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import shutil
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from typing import Any

import numpy as np

from app.config import get_settings
from app.data.markets import MarketCode
from app.models.tune import Space, _compact, _describe, _lower_priority, _write_atomic, narrow_space
from app.rl.train import DEFAULT_PARAMS, Prepared, ppo_params_path
from app.rl.tune import (
    MIN_INVESTED,
    SPACE,
    Journal,
    Params,
    Result,
    Stage,
    Submit,
    Suggester,
    Trial,
    _file_logger,
    _run,
    _start_worker,
    build_folds,
    final_test,
    run_trial,
    save_result,
)

ROUNDS = 3
TRIALS = 100  # per round
SEEDS_PER_TRIAL = 3
REPEATED = 5  # leading settings that run again at the start of each round
REGION = 30  # the next round searches the region of this many leading settings
FINALISTS = 20
FINAL_SEEDS = tuple(range(100, 108))
# Seed variance / variance between settings, from the first full US run: a score from this many seeds
# counts half, the typical score the other half.
PRIOR_SEEDS = 2.0


@dataclass(frozen=True)
class Evidence:
    """Everything known about one setting."""

    params: Params
    score: float  # average over all its seeds, pulled toward the typical score
    seeds: int


def rank(results: Iterable[Result]) -> list[Evidence]:
    """Every setting that ran, best first."""
    scores: dict[str, list[tuple[float, int]]] = {}
    for r in results:
        if "score" in r:
            seeds = len(next(iter(r["sharpe"].values())))
            scores.setdefault(json.dumps(r["params"], sort_keys=True), []).append((r["score"], seeds))
    if not scores:
        return []
    typical = float(np.median([s for runs in scores.values() for s, _ in runs]))
    ranked = []
    for key, runs in scores.items():
        seeds = sum(n for _, n in runs)
        total = sum(s * n for s, n in runs)
        ranked.append(
            Evidence(json.loads(key), (total + PRIOR_SEEDS * typical) / (seeds + PRIOR_SEEDS), seeds)
        )
    return sorted(ranked, key=lambda e: -e.score)


def encode(space: Space, params: Params) -> dict[str, Any] | None:
    """Hyperopt's own values for a setting; None if it lies outside the space."""
    values: dict[str, Any] = {}
    for name, dim in space.items():
        value = params[name]
        if dim.choices:
            if value not in dim.choices:
                return None
            values[name] = dim.choices.index(value)
        elif not dim.lo <= value <= dim.hi:
            return None
        else:
            values[name] = float(value)
    return values


def region(ranked: Sequence[Evidence]) -> Space:
    """Where the leading settings are. Always covers the first few, whatever the others look like."""
    space = narrow_space(SPACE, [(e.score, e.params) for e in ranked], top_share=0, least=REGION)
    for name, dim in space.items():
        full = SPACE[name]
        leading = [e.params[name] for e in ranked[:REPEATED]]
        if dim.choices:
            kept = tuple(c for c in full.choices if c in dim.choices or c in leading)
            space[name] = replace(dim, choices=kept)
        else:
            lo, hi = max(full.lo, min(leading)), min(full.hi, max(leading))
            space[name] = replace(dim, lo=min(dim.lo, lo), hi=max(dim.hi, hi))
    return space


def round_seeds(number: int) -> tuple[int, ...]:
    first = 20 + (number - 1) * SEEDS_PER_TRIAL
    return tuple(range(first, first + SEEDS_PER_TRIAL))


def refine(
    submit: Submit,
    earlier: Sequence[Result],
    journal: Journal,
    log: logging.Logger,
    rounds: int = ROUNDS,
    trials: int = TRIALS,
    at_once: int = 4,
) -> Params:
    """Run every round and the finalists; return the winning setting. Rounds are stages 1, 2, ..."""
    for number in range(1, rounds + 1):
        known = [*earlier, *(r for r in journal.results if r["stage"] < number)]
        _round(submit, known, journal, log, number, Stage(trials, 1.0, round_seeds(number)), at_once)
        ranked = rank([*known, *journal.of(number)])
        for e in ranked[:3]:
            log.info("after round %d: %+.4f from %d seeds params=%s", number, e.score, e.seeds,
                     _compact(e.params))  # fmt: skip

    last = rounds + 1
    ranked = rank([*earlier, *(r for r in journal.results if r["stage"] < last)])
    finalists = [DEFAULT_PARAMS, *(e.params for e in ranked if e.params != DEFAULT_PARAMS)][: FINALISTS + 1]
    stage = Stage(len(finalists), 1.0, FINAL_SEEDS)
    log.info("finalists: the defaults (#0) and the best %d, seeds %s", len(finalists) - 1,
             ",".join(map(str, FINAL_SEEDS)))  # fmt: skip
    done = {r["id"] for r in journal.of(last)}
    waiting: list[Trial] = [(i, p, {}) for i, p in enumerate(finalists) if i not in done]
    _run(submit, journal, log, last, stage, at_once, partial(next, iter(waiting), None))
    best = journal.best(last, 1)
    if not best:
        raise RuntimeError("Every finalist failed; see the log")
    winner: Params = best[0]["params"]
    return winner


def _round(
    submit: Submit,
    known: Sequence[Result],
    journal: Journal,
    log: logging.Logger,
    number: int,
    stage: Stage,
    at_once: int,
) -> None:
    ranked = rank(known)
    if not ranked:
        raise RuntimeError("No finished trials to start from")
    space = region(ranked)
    done = journal.of(number)
    log.info(
        "round %d: %d trials, seeds %s%s; best so far %+.4f; space: %s", number, stage.trials,
        ",".join(map(str, stage.seeds)), f", {len(done)} already done" if done else "",
        ranked[0].score, _describe(space),
    )  # fmt: skip

    suggester = Suggester(space, random_trials=0)
    typical = float(np.median([e.score for e in ranked]))
    inside = [(v, e.score) for e in ranked if (v := encode(space, e.params)) is not None]
    if inside:
        suggester.learn(inside)
    learned = 0

    def catch_up() -> None:
        nonlocal learned
        results = journal.of(number)
        worst = min((r["score"] for r in results if "score" in r), default=typical)
        n = len(stage.seeds)
        new = [
            (r["values"], (r.get("score", worst) * n + PRIOR_SEEDS * typical) / (n + PRIOR_SEEDS))
            for r in results[learned:]
            if r["values"]
        ]
        if new:
            suggester.learn(new)
        learned = len(results)

    used = {r["id"] for r in done}
    ids = iter(i for i in range(stage.trials) if i not in used)

    def next_trial() -> Trial | None:
        trial = next(ids, None)
        if trial is None:
            return None
        if trial < min(REPEATED, len(ranked)):
            return trial, ranked[trial].params, {}  # already learned above, from its earlier seeds
        catch_up()
        return trial, *suggester.next(seed=1000 * number + trial)

    _run(submit, journal, log, number, stage, at_once, next_trial)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--market", choices=[m.value for m in MarketCode], required=True)
    start_from = parser.add_mutually_exclusive_group(required=True)
    start_from.add_argument("--from", dest="source", metavar="RUN_ID", help="a finished full-plan run")
    start_from.add_argument("--resume", metavar="RUN_ID", help="repeat --rounds and --trials with it")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--trials", type=int, default=TRIALS, help="per round")
    parser.add_argument("--workers", type=int, default=4, help="trials at once")
    args = parser.parse_args(argv)
    _lower_priority()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    market = MarketCode(args.market).value
    root = settings.bulk_data_dir / "ppo_tuning"
    run_id = args.resume or datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    work_dir = root / run_id
    from_file = work_dir / f"{market}_refine_from.txt"
    if args.resume and not from_file.exists():
        raise SystemExit(f"Cannot resume: {from_file} does not exist")
    source = args.source or from_file.read_text(encoding="utf-8")
    earlier_file = root / source / f"{market}_ppo_trials.jsonl"
    data_name = root / source / f"{market}_ppo_source.txt"
    if not earlier_file.exists() or not data_name.exists():
        raise SystemExit(f"{root / source} has no {market} run")
    data_file = settings.tuning_dir / data_name.read_text(encoding="utf-8")
    earlier = Journal(earlier_file).results
    _write_atomic(from_file, source.encode())

    log = _file_logger(settings.tuning_log_dir / run_id / f"{market}_ppo_refine.log")
    prepared: Prepared = pickle.loads(data_file.read_bytes())
    folds = work_dir / f"{market}_folds"
    build_folds(prepared, folds, log)
    del prepared  # hundreds of MB the workers need more
    log.info("%s refinement %s of run %s (%d trials), %d workers", market, run_id, source, len(earlier),
             args.workers)  # fmt: skip

    journal = Journal(work_dir / f"{market}_ppo_refine.jsonl")
    start = (str(folds), MIN_INVESTED)
    with ProcessPoolExecutor(args.workers, initializer=_start_worker, initargs=start) as pool:
        # One extra trial is queued, so no worker waits while hyperopt picks the next setting.
        winner = refine(lambda *trial: pool.submit(run_trial, *trial), earlier, journal, log,
                        args.rounds, args.trials, args.workers + 1)  # fmt: skip
    shutil.rmtree(folds)

    finals = journal.of(args.rounds + 1)
    tuned = max(r["score"] for r in finals if "score" in r)
    default = next((r["score"] for r in finals if r["id"] == 0 and "score" in r), -math.inf)
    log.info("winner %+.4f, defaults %+.4f, params=%s", tuned, default, _compact(winner))
    outcomes = final_test(pickle.loads(data_file.read_bytes()), winner, min(args.workers, 3), log)
    old, new = (outcomes[n]["strategies"]["ppo_sizing"]["sharpe"] for n in ("defaults", "tuned"))
    adopted = bool(tuned > default and new > old)
    log.info("adopted=%s", adopted)
    result = {
        "market": market,
        "adopted": adopted,
        "params": winner,
        "trials": len(earlier) + len(journal.results),
        "validation": {"defaults": default, "tuned": tuned},
        "final_test": outcomes,
    }
    if save_result(ppo_params_path(settings.tuning_dir, market), result):
        log.info("saved as the %s result", market)
    else:
        log.info("an earlier run's adopted settings did at least as well and stay in use")


if __name__ == "__main__":
    main()
