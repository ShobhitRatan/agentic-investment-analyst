"""Tune PPO: a broad search, then narrower rounds until they stop helping.

    python -m app.rl.tune --market US
    python -m app.rl.tune --market US --resume 20261225T190000

Three separate stretches of time, so the reported result is honest:
  train       everything before the validation years
  validation  the two years before the final test years; every trial is scored here
  final test  the last three years; only the defaults and the winner are ever run on them

A trial's score is the average Sharpe ratio over several random seeds, because a single PPO run can
look good by luck. Each narrow round searches where the best trials so far cluster. The search stops
after two rounds in a row that improve the best score by less than --min-gain. The winner is used by
app.rl.train only if it beats the defaults on the final test.

Logs (<tuning_log_dir>/<run>/<market>_ppo.log) are for git; <tuning_dir> is gitignored.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import pickle
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hyperopt import Trials

from app.config import get_settings
from app.data.markets import PROFILES, MarketCode
from app.models.tune import (
    Dim,
    Space,
    _compact,
    _completed,
    _describe,
    _lower_priority,
    _search,
    _write_atomic,
    narrow_space,
)
from app.rl.data import Scaler
from app.rl.evaluation import portfolio_returns, sharpe
from app.rl.policy import Layers, SizingPolicy
from app.rl.simulator import Economics
from app.rl.train import (
    DEFAULT_PARAMS,
    Prepared,
    load_universe,
    ppo_params_path,
    prepare,
    training_rows,
    walk_forward,
)

FINAL_TEST_YEARS = 3
VALIDATION_YEARS = 2

SPACE: Space = {
    "steps": Dim(100_000, 1_000_000, log=True, integer=True),
    "learning_rate": Dim(3e-5, 3e-3, log=True),
    "horizon_days": Dim(3, 200, log=True),  # how far ahead rewards count; gamma = 1 - 1 / horizon
    "gae_lambda": Dim(0.7, 1.0),
    "ent_coef": Dim(1e-4, 0.1, log=True),
    "clip_range": Dim(0.1, 0.4),
    "n_epochs": Dim(2, 15, integer=True),
    "n_steps": Dim(choices=(64, 128, 256, 512)),
    "batch_size": Dim(choices=(256, 512, 1024, 2048)),
    "width": Dim(8, 128, log=True, integer=True),
    "depth": Dim(1, 2, integer=True),
    "risk_aversion": Dim(0.3, 30, log=True),
}


@dataclass
class State:
    rounds: list[Trials] = field(default_factory=lambda: [Trials()])
    spaces: list[Space] = field(default_factory=lambda: [dict(SPACE)])


_worker_data: tuple[pd.DataFrame, Scaler, Economics] | None = None


def _load_worker(path: str) -> None:
    global _worker_data
    _worker_data = pickle.loads(Path(path).read_bytes())


def _train_seed(params: dict[str, Any], seed: int) -> Layers:
    from app.rl.ppo import train_network

    assert _worker_data is not None
    rows, scaler, econ = _worker_data
    return train_network(rows, scaler, econ, seed, params)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--market", choices=[m.value for m in MarketCode], required=True)
    parser.add_argument("--universe", choices=["default", "large", "index"], default="index")
    parser.add_argument("--broad-trials", type=int, default=60)
    parser.add_argument("--round-trials", type=int, default=30, help="trials in each narrower round")
    parser.add_argument("--max-rounds", type=int, default=4, help="narrower rounds at most")
    parser.add_argument("--min-gain", type=float, default=0.02, help="Sharpe gain needed to go on")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", metavar="RUN_ID")
    args = parser.parse_args(argv)
    _lower_priority()  # worker processes inherit it
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("hyperopt").setLevel(logging.WARNING)
    settings = get_settings()
    market = MarketCode(args.market)
    run_id = args.resume or datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    run_dir = settings.tuning_dir / run_id
    data_file, state_file = run_dir / f"{market.value}_ppo_data.pkl", run_dir / f"{market.value}_ppo.pkl"
    if args.resume and not data_file.exists():
        raise SystemExit(f"Cannot resume: {data_file} does not exist")
    log = _file_logger(settings.tuning_log_dir / run_id / f"{market.value}_ppo.log")

    if data_file.exists():
        prepared: Prepared = pickle.loads(data_file.read_bytes())
    else:
        frames = asyncio.run(load_universe(args.universe, market, settings))
        prepared = prepare(market, frames)
        _write_atomic(data_file, pickle.dumps(prepared))
    result = tune(prepared, args, state_file, log)
    _write_atomic(
        ppo_params_path(settings.tuning_dir, market.value), json.dumps(result, indent=2).encode("utf-8")
    )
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


def tune(p: Prepared, args: argparse.Namespace, state_file: Path, log: logging.Logger) -> dict[str, Any]:
    profile = PROFILES[p.market]
    validation = p.blocks[-FINAL_TEST_YEARS - VALIDATION_YEARS : -FINAL_TEST_YEARS]
    train = training_rows(p.rows, validation[0][0])
    # The last validation day earns the next day's return, so stop one day before the final test.
    dates = pd.DatetimeIndex(p.rows.index.get_level_values("date"))
    valid = p.rows[(dates >= validation[0][0]) & (dates < validation[-1][-1])]
    econ = Economics(profile.round_trip_cost_bps, profile.risk_free_fallback)
    scaler = Scaler.fit(train)
    worker_file = state_file.with_name(state_file.stem + "_train.pkl")
    _write_atomic(worker_file, pickle.dumps((train, scaler, econ)))
    log.info(
        "%s PPO: %d stocks; train before %s; validation %s -> %s; final test (unseen) from %s",
        p.market.value, train.index.get_level_values("ticker").nunique(), validation[0][0].date(),
        validation[0][0].date(), validation[-1][-1].date(), p.blocks[-FINAL_TEST_YEARS][0].date(),
    )  # fmt: skip
    state: State = pickle.loads(state_file.read_bytes()) if state_file.exists() else State()

    def save() -> None:
        _write_atomic(state_file, pickle.dumps(state))

    with ProcessPoolExecutor(args.workers, initializer=_load_worker, initargs=(str(worker_file),)) as pool:

        def evaluate(params: dict[str, Any]) -> dict[str, Any]:
            jobs = [pool.submit(_train_seed, params, seed) for seed in range(args.seeds)]
            policy = SizingPolicy([j.result() for j in jobs], scaler, econ)
            members = policy.member_positions(valid)
            seeds = [
                sharpe(portfolio_returns(members[c], p.closes, profile), profile) for c in members.columns
            ]
            return {"score": float(np.mean(seeds)), "seeds": seeds}

        default = evaluate(DEFAULT_PARAMS)["score"]
        log.info("defaults: validation Sharpe %+.4f", default)
        budget, best, stale = args.broad_trials, default, 0
        for number in range(args.max_rounds + 1):
            if number == len(state.rounds):
                done = [r for t in state.rounds for r in _completed(t)]
                state.spaces.append(narrow_space(state.spaces[-1], done, top_share=0.15, least=10))
                state.rounds.append(Trials())
            stage = "broad" if number == 0 else f"narrow-{number}"
            log.info("%s space: %s", stage, _describe(state.spaces[number]))
            _search(stage, state.spaces[number], state.rounds[number], budget, evaluate, 42 + number,
                    save, log, checkpoint_every=5)  # fmt: skip
            save()
            score = max((s for s, _ in _completed(state.rounds[number])), default=best)
            log.info("%s finished: best %+.4f, best before %+.4f", stage, score, best)
            gain, best, budget = score - best, max(best, score), args.round_trials
            stale = stale + 1 if number > 0 and gain < args.min_gain else 0
            if stale == 2:
                log.info("stopping: two rounds in a row gained less than %.2f", args.min_gain)
                break
    worker_file.unlink(missing_ok=True)

    done = [r for t in state.rounds for r in _completed(t)]
    best_score, params = max(done, key=lambda r: r[0])
    log.info("winner: validation Sharpe %+.4f params=%s", best_score, _compact(params))
    outcomes = {}
    for name, chosen in (("defaults", DEFAULT_PARAMS), ("tuned", params)):
        _, _, metrics = walk_forward(p, FINAL_TEST_YEARS, 5, chosen, args.workers, final_policy=False)
        s = metrics["strategies"]
        outcomes[name] = metrics
        log.info(
            "final test %-8s Sharpe %s; seeds %s", name,
            ", ".join(f"{k} {v['sharpe']:.2f}" for k, v in s.items()),
            " ".join(f"{x:.2f}" for x in metrics["seed_sharpes"]),
        )  # fmt: skip
    old, new = (outcomes[n]["strategies"]["ppo_sizing"]["sharpe"] for n in ("defaults", "tuned"))
    adopted = bool(best_score > default and new > old)
    log.info("adopted=%s", adopted)
    return {
        "market": p.market.value,
        "adopted": adopted,
        "params": params,
        "trials": len(done),
        "validation": {"defaults": default, "tuned": best_score},
        "final_test": outcomes,
    }


if __name__ == "__main__":
    main()
