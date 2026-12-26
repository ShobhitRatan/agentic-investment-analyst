"""Tune every PPO setting, training every trial at full length.

    python -m app.rl.tune --market US
    python -m app.rl.tune --market US --data 20261225T172148      # reuse that run's price data
    python -m app.rl.tune --market US --resume 20261225T220000 --workers 8

Stages (see STAGES):
  1  400 settings, one seed. Hyperopt picks them, learning from earlier trials.
  2  the best 40, two new seeds
  3  the best 8, eight seeds that no earlier stage used, so a lucky seed cannot win

Short trials do not work: in run 20261225T204534, 10,000 trials at 10% of their steps did not predict
which settings did well with more. Scores rise until about 3 million steps (scripts/ppo_steps.py).

`--plan short` is that earlier search: 10,000 short trials, the best 1,000 and 100 trained for longer.

Every trial is scored on two separate periods, each by a network trained only on earlier dates. The
score is the average Sharpe ratio, lowered for settings that mostly sit in cash. The last three years
are the final test: only the defaults and the winner run on them. app.rl.train uses the winner only if
it beats the defaults there.

Logs (<tuning_log_dir>/<run>/<market>_ppo.log) are for git; <tuning_dir> is gitignored. A run's
progress is saved in <bulk_data_dir>/ppo_tuning, so it can be stopped at any time and resumed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import pickle
import shutil
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from hyperopt import STATUS_OK, Trials, space_eval, tpe
from hyperopt.base import JOB_STATE_DONE, Domain

from app.config import get_settings
from app.data.markets import PROFILES, MarketCode
from app.models.tune import Dim, Space, _compact, _describe, _lower_priority, _write_atomic
from app.rl.folds import Fold
from app.rl.simulator import Economics
from app.rl.train import DEFAULT_PARAMS, Prepared, load_universe, ppo_params_path, prepare, walk_forward

FINAL_TEST_YEARS = 3
# Tried first. The defaults (trial 0) reach every stage, to compare the winner with.
KNOWN = (DEFAULT_PARAMS, DEFAULT_PARAMS | {"steps": 3_000_000})
# Yearly blocks before the final test, counted back from it: (first, last + 1).
PERIODS = {"early": (-3, -2), "recent": (-2, None)}
MIN_INVESTED = 0.6  # below this share invested (what the volatility rule holds), the score drops
CASH_PENALTY = 2.0  # Sharpe lost per unit of share below MIN_INVESTED
RANDOM_TRIALS = 80  # before hyperopt starts learning from the results

SPACE: Space = {
    "steps": Dim(1_000_000, 4_000_000, log=True, integer=True),
    "learning_rate": Dim(3e-5, 5e-3, log=True),
    "lr_decay": Dim(choices=(0, 1)),  # 1: the learning rate falls to zero over the training
    "horizon_days": Dim(2, 250, log=True),  # how far ahead rewards count; gamma = 1 - 1 / horizon
    "gae_lambda": Dim(0.5, 1.0),
    "ent_coef": Dim(1e-5, 0.1, log=True),
    "clip_range": Dim(0.05, 0.5),
    "n_epochs": Dim(2, 15, integer=True),
    "n_steps": Dim(choices=(64, 128, 256, 512)),
    "batch_size": Dim(choices=(256, 512, 1024, 2048)),
    "vf_coef": Dim(0.1, 1.0),
    "max_grad_norm": Dim(0.2, 5, log=True),
    "width": Dim(8, 128, log=True, integer=True),
    "depth": Dim(1, 3, integer=True),
    "risk_aversion": Dim(0.1, 30, log=True),
}


@dataclass(frozen=True)
class Stage:
    trials: int
    share_of_steps: float
    seeds: tuple[int, ...]


STAGES = (
    Stage(400, 1.0, (0,)),
    Stage(40, 1.0, (1, 2)),
    Stage(8, 1.0, tuple(range(10, 18))),
)


@dataclass(frozen=True)
class Plan:
    stages: tuple[Stage, ...] = STAGES
    space: Space = field(default_factory=lambda: SPACE)
    known: tuple[dict[str, Any], ...] = KNOWN
    random_trials: int = RANDOM_TRIALS
    min_invested: float = MIN_INVESTED


PLANS = {
    "full": Plan(),
    "short": Plan(
        (
            Stage(10_000, 0.1, (0,)),
            Stage(1_000, 0.3, (1,)),
            Stage(100, 1.0, (2, 3, 4)),
            Stage(10, 1.0, tuple(range(10, 18))),
        ),
        SPACE | {"steps": Dim(200_000, 3_000_000, log=True, integer=True)},
        (DEFAULT_PARAMS,),
        500,
        0.4,
    ),
}

Params = dict[str, Any]
Trial = tuple[int, Params, dict[str, Any]]  # id, setting, hyperopt's values for it
Result = dict[str, Any]  # stage, params, score, sharpe, invested, seconds (or error)

_folds: dict[str, Fold] = {}
_min_invested = MIN_INVESTED


def _start_worker(folder: str, min_invested: float = MIN_INVESTED) -> None:
    global _min_invested
    _min_invested = min_invested
    _lower_priority()
    for name in PERIODS:
        _folds[name] = Fold.load(Path(folder) / name)


def run_trial(params: Params, share_of_steps: float, seeds: Sequence[int]) -> Result:
    """Train and score one setting on every period and seed (runs in a worker process)."""
    from app.rl.ppo import train_on_arrays

    started = time.perf_counter()
    shorter = params | {"steps": max(1, round(params["steps"] * share_of_steps))}
    sharpes: dict[str, list[float]] = {}
    invested = []
    try:
        for name, fold in _folds.items():
            for seed in seeds:
                data = (fold.features, fold.returns, fold.sizes)
                sharpe, share = fold.score(train_on_arrays(data, fold.econ, seed, shorter))
                sharpes.setdefault(name, []).append(sharpe)
                invested.append(share)
        average = float(np.mean([np.mean(s) for s in sharpes.values()]))
        share = float(np.mean(invested))
        score = average - CASH_PENALTY * max(0.0, _min_invested - share)
        if not math.isfinite(score):
            raise ValueError("score is not finite")
    except Exception as exc:  # one bad combination must not end the search
        return {"error": f"{type(exc).__name__}: {exc}", "seconds": time.perf_counter() - started}
    return {"score": score, "sharpe": sharpes, "invested": share, "seconds": time.perf_counter() - started}


class Suggester:
    """Hyperopt's TPE, asked for one setting at a time while other trials are still running."""

    def __init__(self, space: Space, random_trials: int) -> None:
        self.space = space
        self.expression = {name: dim.expression(name) for name, dim in space.items()}
        self.domain = Domain(lambda p: 0.0, self.expression)
        self.trials = Trials()
        self.random_trials = random_trials

    def next(self, seed: int) -> tuple[Params, dict[str, Any]]:
        """The setting, and hyperopt's own values for it (needed by `learn`)."""
        doc = tpe.suggest(self.trials.new_trial_ids(1), self.domain, self.trials, seed,
                          n_startup_jobs=self.random_trials)[0]  # fmt: skip
        values = {k: v[0].item() if hasattr(v[0], "item") else v[0] for k, v in doc["misc"]["vals"].items()}
        raw = space_eval(self.expression, values)
        return {name: dim.decode(raw[name]) for name, dim in self.space.items()}, values

    def learn(self, results: Sequence[tuple[dict[str, Any], float]]) -> None:
        ids = self.trials.new_trial_ids(len(results))
        docs = self.trials.new_trial_docs(
            ids,
            [None] * len(ids),
            [{"status": STATUS_OK, "loss": -score} for _, score in results],
            [
                {
                    "tid": i,
                    "cmd": self.domain.cmd,
                    "idxs": {k: [i] for k in v},
                    "vals": {k: [x] for k, x in v.items()},
                }
                for i, (v, _) in zip(ids, results, strict=True)
            ],
        )
        for doc in docs:
            doc["state"] = JOB_STATE_DONE
        self.trials.insert_trial_docs(docs)
        self.trials.refresh()


class Journal:
    """Every finished trial, one JSON line each, so a stopped run continues where it was."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.results: list[Result] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    self.results.append(json.loads(line))
                except json.JSONDecodeError:  # cut off when the run was stopped
                    continue
            # Rewritten so that new lines never continue a cut-off one.
            _write_atomic(path, "".join(json.dumps(r) + "\n" for r in self.results).encode())

    def add(self, result: Result) -> None:
        self.results.append(result)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")

    def of(self, stage: int) -> list[Result]:
        return [r for r in self.results if r["stage"] == stage]

    def best(self, stage: int, n: int) -> list[Result]:
        return sorted((r for r in self.of(stage) if "score" in r), key=lambda r: -r["score"])[:n]


Submit = Callable[[Params, float, Sequence[int]], "Future[Result]"]


def search(
    submit: Submit,
    journal: Journal,
    log: logging.Logger,
    plan: Plan = PLANS["full"],
    at_once: int = 4,
) -> Params:
    """Run every stage and return the winning setting."""
    for number, stage in enumerate(plan.stages, start=1):
        done = journal.of(number)
        log.info(
            "stage %d: %d trials, %.0f%% of the steps, seeds %s%s", number, stage.trials,
            100 * stage.share_of_steps, ",".join(map(str, stage.seeds)),
            f"; {len(done)} already done" if done else "",
        )  # fmt: skip
        if number == 1:
            _first_stage(submit, journal, log, plan, at_once)
        else:
            finished = {r["id"] for r in done}
            chosen = journal.best(number - 1, stage.trials)
            waiting: list[Trial] = [
                (r["id"], r["params"], {})
                for r in [{"id": 0, "params": DEFAULT_PARAMS}, *(c for c in chosen if c["id"] != 0)]
                if r["id"] not in finished
            ]
            upcoming = iter(waiting)
            _run(submit, journal, log, number, stage, at_once, partial(next, upcoming, None))
        top = journal.best(number, 3)
        if not top:
            raise RuntimeError(f"Every trial of stage {number} failed; see the log")
        for r in top:
            log.info("stage %d top: #%d score %+.4f invested %.0f%% params=%s", number, r["id"], r["score"],
                     100 * r["invested"], _compact(r["params"]))  # fmt: skip
    best: Params = journal.best(len(plan.stages), 1)[0]["params"]
    return best


def _first_stage(submit: Submit, journal: Journal, log: logging.Logger, plan: Plan, at_once: int) -> None:
    """The plan's known settings first; hyperopt picks the rest."""
    stage = plan.stages[0]
    suggester = Suggester(plan.space, plan.random_trials)
    done = journal.of(1)
    learned = 0

    def catch_up() -> None:
        nonlocal learned
        done = journal.of(1)
        # A failed trial counts as the worst one, or hyperopt would keep picking similar settings.
        worst = min((r["score"] for r in done if "score" in r), default=-1.0)
        new = [(r["values"], r.get("score", worst)) for r in done[learned:] if r["values"]]
        if new:
            suggester.learn(new)
        learned = len(done)

    used = {r["id"] for r in done}
    ids = iter(i for i in range(stage.trials) if i not in used)

    def next_trial() -> Trial | None:
        trial = next(ids, None)
        if trial is None:
            return None
        if trial < len(plan.known):
            return trial, plan.known[trial], {}
        catch_up()
        return trial, *suggester.next(seed=trial)

    _run(submit, journal, log, 1, stage, at_once, next_trial)


def _run(
    submit: Submit,
    journal: Journal,
    log: logging.Logger,
    number: int,
    stage: Stage,
    at_once: int,
    next_trial: Callable[[], Trial | None],
) -> None:
    """Keep `at_once` trials running until `next_trial` has no more."""
    running: dict[Future[Result], Trial] = {}
    count = len(journal.of(number))
    best = max((r["score"] for r in journal.best(number, 1)), default=-math.inf)
    more = True
    while more or running:
        while more and len(running) < at_once:
            trial = next_trial()
            if trial is None:
                more = False
            else:
                running[submit(trial[1], stage.share_of_steps, stage.seeds)] = trial
        if not running:
            break
        for future in wait(running, return_when=FIRST_COMPLETED).done:
            identity, params, values = running.pop(future)
            result = future.result()
            journal.add({"stage": number, "id": identity, "params": params, "values": values, **result})
            count += 1
            if "error" in result:
                log.info("s%d %5d/%d #%d FAILED %s params=%s", number, count, stage.trials, identity,
                         result["error"], _compact(params))  # fmt: skip
                continue
            star = " *" if result["score"] > best else ""
            best = max(best, result["score"])
            log.info(
                "s%d %5d/%d #%d score %+.4f best %+.4f%s %s invested %.0f%% %.0fs params=%s",
                number, count, stage.trials, identity, result["score"], best, star,
                " ".join(f"{k} {np.mean(v):+.2f}" for k, v in result["sharpe"].items()),
                100 * result["invested"], result["seconds"], _compact(params),
            )  # fmt: skip


def build_folds(p: Prepared, folder: Path, log: logging.Logger) -> None:
    profile = PROFILES[p.market]
    econ = Economics(profile.round_trip_cost_bps, profile.risk_free_fallback)
    before_test = p.blocks[:-FINAL_TEST_YEARS]
    for name, (first, last) in PERIODS.items():
        blocks = before_test[first:last]
        # The last day of a period earns the next day's return, so stop a day before the period ends.
        fold = Fold.build(p.rows, blocks[0][0], blocks[-1][-1], econ)
        fold.save(folder / name)
        log.info("%s period: %d stocks, train before %s, score to %s", name, len(fold.sizes),
                 blocks[0][0].date(), blocks[-1][-1].date())  # fmt: skip


def final_test(p: Prepared, winner: Params, workers: int, log: logging.Logger) -> dict[str, Any]:
    outcomes = {}
    for name, chosen in (("defaults", DEFAULT_PARAMS), ("tuned", winner)):
        _, _, metrics = walk_forward(p, FINAL_TEST_YEARS, 5, chosen, workers, final_policy=False)
        outcomes[name] = metrics
        log.info(
            "final test %-8s Sharpe %s; seeds %s", name,
            ", ".join(f"{k} {v['sharpe']:.2f}" for k, v in metrics["strategies"].items()),
            " ".join(f"{x:.2f}" for x in metrics["seed_sharpes"]),
        )  # fmt: skip
    return outcomes


def save_result(path: Path, result: dict[str, Any]) -> bool:
    """Save it, unless settings adopted from an earlier run did at least as well on the final test."""

    def final(r: dict[str, Any]) -> float:
        return float(r["final_test"]["tuned"]["strategies"]["ppo_sizing"]["sharpe"])

    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["adopted"] and not (result["adopted"] and final(result) > final(old)):
            return False
    _write_atomic(path, json.dumps(result, indent=2).encode("utf-8"))
    return True


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--market", choices=[m.value for m in MarketCode], required=True)
    parser.add_argument("--universe", choices=["default", "large", "index"], default="index")
    parser.add_argument("--plan", choices=list(PLANS), default="full", help="repeat it when resuming")
    parser.add_argument("--trials", type=int, help="settings tried in stage 1")
    parser.add_argument("--workers", type=int, default=4, help="trials at once (~0.3 GB RAM each)")
    parser.add_argument("--data", metavar="RUN_ID", help="use the price data saved by this earlier run")
    parser.add_argument("--resume", metavar="RUN_ID")
    args = parser.parse_args(argv)
    plan = PLANS[args.plan]
    if args.trials:
        plan = replace(plan, stages=(replace(plan.stages[0], trials=args.trials), *plan.stages[1:]))
    _lower_priority()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("hyperopt").setLevel(logging.WARNING)
    settings = get_settings()
    market = MarketCode(args.market)
    run_id = args.resume or datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    run_dir = settings.tuning_dir / run_id
    data_file = (settings.tuning_dir / args.data if args.data else run_dir) / f"{market.value}_ppo_data.pkl"
    # Rewritten every few seconds, so kept out of the project folder, which may be synced to a cloud drive.
    work_dir = settings.bulk_data_dir / "ppo_tuning" / run_id
    source_file = work_dir / f"{market.value}_ppo_source.txt"  # where a resumed run finds its data
    if args.resume:
        if not source_file.exists():
            raise SystemExit(f"Cannot resume: {source_file} does not exist")
        data_file = settings.tuning_dir / source_file.read_text(encoding="utf-8")
    elif args.data and not data_file.exists():
        raise SystemExit(f"{data_file} does not exist")
    log = _file_logger(settings.tuning_log_dir / run_id / f"{market.value}_ppo.log")

    if data_file.exists():
        prepared: Prepared = pickle.loads(data_file.read_bytes())
    else:
        prepared = prepare(market, asyncio.run(load_universe(args.universe, market, settings)))
        _write_atomic(data_file, pickle.dumps(prepared))
    _write_atomic(source_file, data_file.relative_to(settings.tuning_dir).as_posix().encode())
    folds = work_dir / f"{market.value}_folds"
    build_folds(prepared, folds, log)
    del prepared  # hundreds of MB the workers need more
    log.info(
        "%s PPO run %s, %d workers; space: %s", market.value, run_id, args.workers, _describe(plan.space)
    )

    journal = Journal(work_dir / f"{market.value}_ppo_trials.jsonl")
    start = (str(folds), plan.min_invested)
    with ProcessPoolExecutor(args.workers, initializer=_start_worker, initargs=start) as pool:
        # One extra trial is queued, so no worker waits while hyperopt picks the next setting.
        winner = search(lambda *trial: pool.submit(run_trial, *trial), journal, log, plan, args.workers + 1)
    shutil.rmtree(folds)

    last = len(plan.stages)
    tuned = journal.best(last, 1)[0]["score"]
    default = next((r["score"] for r in journal.of(last) if r["id"] == 0 and "score" in r), -math.inf)
    log.info("winner %+.4f, defaults %+.4f, params=%s", tuned, default, _compact(winner))
    outcomes = final_test(pickle.loads(data_file.read_bytes()), winner, min(args.workers, 3), log)
    old, new = (outcomes[n]["strategies"]["ppo_sizing"]["sharpe"] for n in ("defaults", "tuned"))
    adopted = bool(tuned > default and new > old)
    log.info("adopted=%s", adopted)
    result = {
        "market": market.value,
        "adopted": adopted,
        "params": winner,
        "trials": len(journal.of(1)),
        "validation": {"defaults": default, "tuned": tuned},
        "final_test": outcomes,
    }
    if save_result(ppo_params_path(settings.tuning_dir, market.value), result):
        log.info("saved as the %s result", market.value)
    else:
        log.info("an earlier run's adopted settings did at least as well and stay in use")
    print(json.dumps(result, indent=2))


def _file_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("ppo-tune")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(handler)
    return log


if __name__ == "__main__":
    main()
