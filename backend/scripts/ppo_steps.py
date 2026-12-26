"""Does longer PPO training help? Trains the same settings for more and more steps.

    python -m scripts.ppo_steps --market US --run 20261225T204534 --data 20261225T172148

Compares the defaults with the winner of a finished app.rl.tune run, scored on the same two periods
as the search. The final test years are not used. Results go to <tuning_log_dir>/<run>/<market>_steps.log.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from app.config import get_settings
from app.rl.train import DEFAULT_PARAMS, ppo_params_path
from app.rl.tune import _file_logger, _start_worker, build_folds, run_trial


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--market", choices=["US", "IN"], required=True)
    parser.add_argument("--run", required=True, help="finished tuning run, for the log folder")
    parser.add_argument("--data", required=True, help="run that saved the price data")
    parser.add_argument("--steps", type=int, nargs="+", default=[500_000, 1_000_000, 2_000_000, 3_000_000])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--settings", choices=["defaults", "tuned"], nargs="+", default=["defaults", "tuned"])
    args = parser.parse_args()
    settings = get_settings()
    log = _file_logger(settings.tuning_log_dir / args.run / f"{args.market}_steps.log")
    folds = settings.bulk_data_dir / "ppo_tuning" / args.run / f"{args.market}_steps_folds"
    data_file = settings.tuning_dir / args.data / f"{args.market}_ppo_data.pkl"
    build_folds(pickle.loads(data_file.read_bytes()), folds, log)
    tuned = json.loads(ppo_params_path(settings.tuning_dir, args.market).read_text(encoding="utf-8"))[
        "params"
    ]
    chosen = {k: v for k, v in {"defaults": DEFAULT_PARAMS, "tuned": tuned}.items() if k in args.settings}
    results: dict[tuple[str, int], list[dict]] = {}  # type: ignore[type-arg]
    with ProcessPoolExecutor(args.workers, initializer=_start_worker, initargs=(str(folds),)) as pool:
        jobs = {
            pool.submit(run_trial, params | {"steps": steps}, 1.0, (100 + seed,)): (name, steps)
            for steps in sorted(args.steps, reverse=True)  # longest first, so none is left for the end
            for name, params in chosen.items()
            for seed in range(args.seeds)
        }
        for job in as_completed(jobs):
            (name, steps), r = jobs[job], job.result()
            log.info("%-8s %9d steps: %s", name, steps, json.dumps(r))
            if "error" not in r:
                results.setdefault((name, steps), []).append(r)
    log.info("setting       steps  score  spread  early  recent  invested")
    for (name, steps), rs in sorted(results.items()):
        scores = [r["score"] for r in rs]
        early, recent = (np.mean([r["sharpe"][k] for r in rs]) for k in ("early", "recent"))
        log.info("%-8s %10d %6.2f %7.2f %6.2f %7.2f %8.0f%%", name, steps, np.mean(scores), np.std(scores),
                 early, recent, 100 * np.mean([r["invested"] for r in rs]))  # fmt: skip
    shutil.rmtree(folds)


if __name__ == "__main__":
    main()
