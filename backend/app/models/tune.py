"""Hyperparameter tuning with hyperopt (TPE): a broad search, then a narrowed one.

    python -m app.models.tune                                  # all models, both markets
    python -m app.models.tune --markets US --models vol_outlook
    python -m app.models.tune --broad-trials 1000 --narrow-trials 300 --workers 3
    python -m app.models.tune --resume 20261225T150000         # continue an interrupted run

Per market and model:
  1. broad   wide ranges, 1,000 trials by default.
  2. narrow  ranges shrunk to where the best broad trials cluster, then searched again.
  3. holdout the winner and the current defaults are both scored on the last walk-forward
             periods, which the search never saw. Training picks the tuned parameters up only
             if they win there (see `load_tuned_params` in train.py).

Trials are scored by out-of-sample skill (0 = no better than base rates, higher is better) on
the same purged walk-forward periods as training, minus the holdout ones.

Files: <tuning_log_dir>/<run>/<market>_<model>.log is committed; everything in <tuning_dir>
(checkpoints, data snapshots, parameter files) is gitignored.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import logging
import math
import os
import pickle
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from hyperopt import STATUS_FAIL, STATUS_OK, Trials, fmin, hp, tpe
from sklearn.metrics import log_loss, roc_auc_score

from app.config import get_settings
from app.data.markets import MarketCode
from app.models.dataset import build_panel
from app.models.growth_model import GROWTH_PARAMS, fit_growth_model, growth_metrics
from app.models.labels import CLASSES, GROWTH_HORIZONS
from app.models.signal_model import SIGNAL_PARAMS, fit_signal_model, signal_metrics
from app.models.train import (
    TUNABLE_MODELS,
    TrainingConfig,
    load_feature_frames,
    tuned_params_path,
)
from app.models.validation import walk_forward_splits
from app.models.vol_outlook import HORIZON as VOL_HORIZON
from app.models.vol_outlook import PARAMS as VOL_PARAMS
from app.models.vol_outlook import build_outlook_data, fit_vol_outlook
from app.schemas.market import Period

Params = dict[str, Any]
Scores = dict[str, float]

DEFAULTS: dict[str, Params] = {
    "signal": SIGNAL_PARAMS,
    "growth": GROWTH_PARAMS,
    "vol_outlook": VOL_PARAMS,
}
CHECKPOINT_EVERY = 25
HOLDOUT_FOLDS = 2
SPARE_THREADS = 4  # CPU threads left free for the rest of the machine
MIN_FOLD_TEST_ROWS = 50


# --- search space -----------------------------------------------------------------------


@dataclass(frozen=True)
class Dim:
    """One numeric range (optionally log-scaled / integer) or a list of choices."""

    lo: float = 0.0
    hi: float = 0.0
    log: bool = False
    integer: bool = False
    choices: tuple[Any, ...] = ()

    def expression(self, name: str) -> Any:
        if self.choices:
            return hp.choice(name, list(self.choices))
        if self.log:
            return hp.loguniform(name, math.log(self.lo), math.log(self.hi))
        return hp.uniform(name, self.lo, self.hi)

    def decode(self, value: Any) -> Any:
        if self.choices:
            return value
        v = min(max(float(value), self.lo), self.hi)
        return int(round(v)) if self.integer else v


Space = dict[str, Dim]

BROAD_SPACE: Space = {
    "n_estimators": Dim(50, 800, log=True, integer=True),
    "learning_rate": Dim(0.003, 0.3, log=True),
    "num_leaves": Dim(3, 64, log=True, integer=True),
    "max_depth": Dim(2, 12, integer=True),
    "min_child_samples": Dim(10, 1000, log=True, integer=True),
    "subsample": Dim(0.4, 1.0),
    "colsample_bytree": Dim(0.2, 1.0),
    "reg_alpha": Dim(1e-4, 10, log=True),
    "reg_lambda": Dim(1e-3, 100, log=True),
    "min_split_gain": Dim(1e-6, 1, log=True),
}


def broad_space(model: str) -> Space:
    if model == "signal":
        return {**BROAD_SPACE, "class_weight": Dim(choices=("balanced", None))}
    return dict(BROAD_SPACE)


def narrow_space(
    broad: Space, results: Sequence[tuple[float, Params]], top_share: float = 0.05, least: int = 20
) -> Space:
    """Shrink each range to the 10th-90th percentile of the best trials, plus a 5% margin.

    `results` is (score, params), higher score = better. Never extends past the broad range.
    """
    best = sorted(results, key=lambda r: r[0], reverse=True)[
        : max(least, int(len(results) * top_share))
    ]
    if not best:
        return dict(broad)
    out: Space = {}
    for name, dim in broad.items():
        values = [p[name] for _, p in best]
        if dim.choices:
            kept = tuple(c for c in dim.choices if values.count(c) >= 0.2 * len(values))
            out[name] = Dim(choices=kept or dim.choices)
            continue
        scale: Callable[[float], float] = math.log if dim.log else float
        lo, hi = (float(q) for q in np.quantile([scale(v) for v in values], [0.1, 0.9]))
        margin = 0.05 * (scale(dim.hi) - scale(dim.lo))
        lo, hi = lo - margin, hi + margin
        if dim.log:
            lo, hi = math.exp(lo), math.exp(hi)
        out[name] = Dim(
            max(lo, dim.lo), min(hi, dim.hi), log=dim.log, integer=dim.integer
        )
    return out


# --- scoring ----------------------------------------------------------------------------


@dataclass
class Slice:
    """Prepared train/test rows for one walk-forward period (and one horizon)."""

    period: int
    group: str  # horizon, for growth; scores are averaged within a group, then across groups
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    fwd_test: pd.Series | None = None


@dataclass
class TuningData:
    search: list[Slice]
    holdout: list[Slice]


def _slices(
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int,
    cfg: TrainingConfig,
    min_rows: int,
    fwd: pd.Series | None = None,
    group: str = "",
) -> TuningData:
    """Production walk-forward periods, with the last HOLDOUT_FOLDS set aside.

    Labels look `horizon` sessions ahead, so search test rows whose label would reach into
    the holdout are dropped as well.
    """
    dates = pd.DatetimeIndex(X.index.get_level_values("date"))
    udates = pd.DatetimeIndex(dates.unique()).sort_values()
    # Period numbers follow the calendar blocks, also when early folds are skipped.
    folds = walk_forward_splits(udates, cfg.n_splits, horizon, min_train=cfg.min_train)
    first = cfg.n_splits - len(folds)
    data = TuningData([], [])
    if len(folds) <= HOLDOUT_FOLDS:
        return data
    holdout_start = int(udates.searchsorted(folds[-HOLDOUT_FOLDS].test_dates[0]))
    last_search_date = udates[holdout_start - horizon - 1]
    labeled = y.notna().to_numpy()
    for i, fold in enumerate(folds):
        is_holdout = i >= len(folds) - HOLDOUT_FOLDS
        train = dates.isin(fold.train_dates) & labeled
        test = dates.isin(fold.test_dates) & labeled
        if not is_holdout:
            test &= dates <= last_search_date
        if (
            train.sum() < min_rows
            or test.sum() < MIN_FOLD_TEST_ROWS
            or y[train].nunique() < 2
        ):
            continue
        part = Slice(
            first + i,
            group,
            X[train],
            y[train],
            X[test],
            y[test],
            None if fwd is None else fwd[test],
        )
        (data.holdout if is_holdout else data.search).append(part)
    return data


def prepare_data(
    model: str, frames: Mapping[str, pd.DataFrame], cfg: TrainingConfig
) -> TuningData:
    if model == "vol_outlook":
        vo = build_outlook_data(frames)
        return _slices(vo.X, vo.y, VOL_HORIZON, cfg, min_rows=300)
    panel = build_panel(frames, cfg.horizon, cfg.vol_multiple)
    if model == "signal":
        return _slices(
            panel.X,
            panel.y_signal,
            cfg.horizon,
            cfg,
            min_rows=300,
            fwd=panel.fwd_signal_return,
        )
    data = TuningData([], [])
    for h in GROWTH_HORIZONS:
        part = _slices(
            panel.X,
            panel.y_growth[h],
            h,
            cfg,
            min_rows=cfg.growth_min_rows,
            group=str(h),
        )
        data.search += part.search
        data.holdout += part.holdout
    return data


def score_slice(model: str, s: Slice, params: Params, horizon: int) -> Scores:
    """Out-of-sample `skill` vs. training base rates, plus secondary metrics for the log."""
    if model == "signal":
        fitted = fit_signal_model(s.X_train, s.y_train, horizon, params)
        assert s.fwd_test is not None
        prior = {c: fitted.class_prior.get(c, 0.0) for c in CLASSES}
        m = signal_metrics(s.y_test, fitted.predict_proba(s.X_test), s.fwd_test, prior)
        return {
            "skill": m["brier_skill"],
            "balanced_accuracy": m["balanced_accuracy"],
            "buy_edge": m["buy_edge"],
        }
    if model == "growth":
        h = int(s.group)
        gm = fit_growth_model(s.X_train, {h: s.y_train}, params, min_rows=1)
        g = growth_metrics(s.y_test, gm.predict(s.X_test)[h], s.y_train)
        return {"skill": g["pinball_skill_mean"], "coverage_10_90": g["coverage_10_90"]}
    p = fit_vol_outlook(s.X_train, s.y_train, params).predict(s.X_test).to_numpy()
    y = s.y_test.to_numpy()
    base = np.full(len(y), float(s.y_train.mean()))
    skill = 1 - log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]) / log_loss(
        y, base, labels=[0, 1]
    )
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return {
        "skill": float(skill),
        "accuracy": float(((p >= 0.5) == y).mean()),
        "auc": auc,
    }


def score_params(
    model: str,
    slices: Sequence[Slice],
    params: Params,
    horizon: int,
    threads: int = 1,
) -> dict[str, Any]:
    """Slices run side by side on 2 LightGBM threads each: faster than one slice on all threads."""
    params = {**params, "n_jobs": min(2, threads)}
    with ThreadPoolExecutor(max(1, threads // 2)) as pool:
        scores = list(pool.map(lambda s: score_slice(model, s, params, horizon), slices))
    scored = pd.DataFrame(
        [{"period": s.period, "group": s.group, **m} for s, m in zip(slices, scores, strict=True)]
    )
    by_group = scored.drop(columns="period").groupby("group").mean()
    by_period = scored.groupby("period")["skill"].mean()
    return {
        "score": float(by_group["skill"].mean()),
        "by_period": {int(cast(int, k)): float(v) for k, v in by_period.items()},
        "metrics": {str(k): float(v) for k, v in by_group.mean().items()},
    }


# --- one study (market x model) ---------------------------------------------------------


@dataclass(frozen=True)
class StudySpec:
    run_id: str
    market: str
    model: str
    broad_trials: int
    narrow_trials: int
    seed: int
    threads: int
    tuning_dir: Path
    log_dir: Path

    @property
    def run_dir(self) -> Path:
        return self.tuning_dir / self.run_id

    @property
    def checkpoint(self) -> Path:
        return self.run_dir / f"{self.market}_{self.model}_trials.pkl"

    @property
    def log_file(self) -> Path:
        return self.log_dir / self.run_id / f"{self.market}_{self.model}.log"


@dataclass
class StudyState:
    broad: Trials = field(default_factory=Trials)
    narrow: Trials = field(default_factory=Trials)
    narrow_dims: Space | None = None


def snapshot_path(tuning_dir: Path, run_id: str, market: str) -> Path:
    return tuning_dir / run_id / f"{market}_data.pkl"


def _write_atomic(path: Path, data: bytes) -> None:
    """Replace `path` in one step; retries because OneDrive or antivirus may briefly lock it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.5 * (attempt + 1))


def _compact(params: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            k: float(f"{v:.4g}") if isinstance(v, float) else v
            for k, v in params.items()
        },
        separators=(",", ":"),
    )


def _describe(space: Space) -> str:
    return ", ".join(
        (
            f"{n}={list(d.choices)}"
            if d.choices
            else f"{n}=[{d.lo:.4g}, {d.hi:.4g}]{' log' if d.log else ''}"
        )
        for n, d in space.items()
    )


def _completed(trials: Trials) -> list[tuple[float, Params]]:
    return [
        (-r["loss"], r["params"]) for r in trials.results if r["status"] == STATUS_OK
    ]


def _logger(spec: StudySpec) -> logging.Logger:
    logger = logging.getLogger(f"tune.{spec.run_id}.{spec.market}.{spec.model}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        spec.log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(spec.log_file, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
    return logger


def _search(
    stage: str,
    space: Space,
    trials: Trials,
    budget: int,
    evaluate: Callable[[Params], dict[str, Any]],
    seed: int,
    save: Callable[[], None],
    log: logging.Logger,
    checkpoint_every: int | None = None,
) -> None:
    count = len(trials.trials)
    best = max((s for s, _ in _completed(trials)), default=-math.inf)
    if count:
        log.info("%s: resuming after %d completed trials", stage, count)

    def objective(raw: dict[str, Any]) -> dict[str, Any]:
        nonlocal count, best
        params = {name: dim.decode(raw[name]) for name, dim in space.items()}
        count += 1
        started = time.perf_counter()
        try:
            result = evaluate(params)
            if not math.isfinite(result["score"]):
                raise ValueError("score is not finite")
        except Exception as exc:  # one bad combination must not end the search
            log.info(
                "%s %4d/%d FAILED %s params=%s",
                stage,
                count,
                budget,
                exc,
                _compact(params),
            )
            return {"status": STATUS_FAIL, "params": params}
        improved = result["score"] > best
        best = max(best, result["score"])
        log.info(
            "%s %4d/%d skill=%+.5f best=%+.5f%s %.1fs params=%s",
            stage, count, budget, result["score"], best, " *" if improved else "",
            time.perf_counter() - started, _compact(params),
        )  # fmt: skip
        return {"status": STATUS_OK, "loss": -result["score"], "params": params}

    expression = {name: dim.expression(name) for name, dim in space.items()}
    while (done := len(trials.trials)) < budget:
        fmin(
            objective,
            expression,
            algo=tpe.suggest,
            max_evals=min(done + (checkpoint_every or CHECKPOINT_EVERY), budget),
            trials=trials,
            rstate=np.random.default_rng(
                [seed, done]
            ),  # same sequence whether or not resumed
            return_argmin=False,
            show_progressbar=False,
            verbose=False,
        )
        save()


def run_study(spec: StudySpec) -> dict[str, Any]:
    logging.getLogger("hyperopt").setLevel(logging.WARNING)
    log = _logger(spec)
    frames, cfg = pickle.loads(
        snapshot_path(spec.tuning_dir, spec.run_id, spec.market).read_bytes()
    )
    data = prepare_data(spec.model, frames, cfg)
    if not data.search or not data.holdout:
        raise ValueError(f"{spec.market}/{spec.model}: not enough history to tune")
    state: StudyState = (
        pickle.loads(spec.checkpoint.read_bytes())
        if spec.checkpoint.exists()
        else StudyState()
    )

    def save() -> None:
        _write_atomic(spec.checkpoint, pickle.dumps(state))

    def evaluate(
        params: Params, slices: Sequence[Slice] = data.search
    ) -> dict[str, Any]:
        return score_params(spec.model, slices, params, cfg.horizon, spec.threads)

    def span(slices: Sequence[Slice]) -> str:
        days = [s.X_test.index.get_level_values("date") for s in slices]
        return f"{min(d.min() for d in days).date()} -> {max(d.max() for d in days).date()}"

    log.info("study %s/%s run=%s seed=%d tickers=%s", spec.market, spec.model, spec.run_id, spec.seed,
             ",".join(sorted(frames)))  # fmt: skip
    log.info(
        "search test dates %s; holdout test dates %s",
        span(data.search),
        span(data.holdout),
    )
    default_search = evaluate({})
    log.info(
        "defaults: search skill=%+.5f %s",
        default_search["score"],
        _compact(default_search["metrics"]),
    )

    broad = broad_space(spec.model)
    log.info("broad space: %s", _describe(broad))
    _search(
        "broad", broad, state.broad, spec.broad_trials, evaluate, spec.seed, save, log
    )

    if spec.narrow_trials:
        if state.narrow_dims is None:
            state.narrow_dims = narrow_space(broad, _completed(state.broad))
            save()
        log.info("narrow space: %s", _describe(state.narrow_dims))
        _search(
            "narrow",
            state.narrow_dims,
            state.narrow,
            spec.narrow_trials,
            evaluate,
            spec.seed + 1,
            save,
            log,
        )

    done = [("broad", *r) for r in _completed(state.broad)] + [
        ("narrow", *r) for r in _completed(state.narrow)
    ]
    if not done:
        raise RuntimeError(
            f"{spec.market}/{spec.model}: every trial failed, see {spec.log_file}"
        )
    stage, best_score, best_params = max(done, key=lambda r: r[1])
    default_hold = evaluate({}, data.holdout)
    tuned_hold = evaluate(best_params, data.holdout)
    adopted, reason = adoption(
        default_search["score"], best_score, default_hold, tuned_hold
    )
    failed = len(state.broad.trials) + len(state.narrow.trials) - len(done)
    log.info(
        "best (%s stage): search skill=%+.5f params=%s",
        stage,
        best_score,
        _compact(best_params),
    )
    for name, h in (("defaults", default_hold), ("tuned", tuned_hold)):
        log.info(
            "holdout %-8s skill=%+.5f by_period=%s %s",
            name, h["score"], _compact(h["by_period"]), _compact(h["metrics"]),
        )  # fmt: skip
    log.info(
        "adopted=%s (%s); trials=%d failed=%d",
        adopted,
        reason,
        len(done) + failed,
        failed,
    )

    result = {
        "run_id": spec.run_id,
        "market": spec.market,
        "model": spec.model,
        "adopted": adopted,
        "reason": reason,
        "params": best_params,
        "stage": stage,
        "trials": len(done) + failed,
        "failed": failed,
        "search": {"default": default_search["score"], "tuned": best_score},
        "holdout": {"default": default_hold, "tuned": tuned_hold},
    }
    _write_atomic(
        tuned_params_path(spec.tuning_dir, spec.market, spec.model),
        json.dumps(result, indent=2).encode("utf-8"),
    )
    return result


def adoption(
    default_search: float,
    tuned_search: float,
    default_hold: dict[str, Any],
    tuned_hold: dict[str, Any],
) -> tuple[bool, str]:
    """Tuned parameters must beat the defaults on the search and in every holdout period."""
    if tuned_search <= default_search:
        return False, "search found nothing better than the defaults"
    if tuned_hold["score"] <= default_hold["score"]:
        return (
            False,
            f"holdout skill {tuned_hold['score']:+.4f} vs defaults {default_hold['score']:+.4f}",
        )
    before, after = default_hold["by_period"], tuned_hold["by_period"]
    wins = sum(after[k] > before[k] for k in before)
    if wins < len(before):
        return (
            False,
            f"better than the defaults in only {wins} of {len(before)} holdout periods",
        )
    return (
        True,
        f"holdout skill {tuned_hold['score']:+.4f} vs defaults {default_hold['score']:+.4f}",
    )


# --- main entry -------------------------------------------------------------------------


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _lower_priority() -> None:
    """Searches run for hours: let interactive programs go first."""
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        below_normal = 0x4000
        kernel32.SetPriorityClass(ctypes.c_void_p(kernel32.GetCurrentProcess()), below_normal)
    else:
        os.nice(10)


def _non_negative(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return n


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    markets = [m.value for m in MarketCode]
    parser.add_argument("--markets", nargs="+", choices=markets, default=markets)
    parser.add_argument(
        "--models", nargs="+", choices=TUNABLE_MODELS, default=list(TUNABLE_MODELS)
    )
    parser.add_argument("--broad-trials", type=_positive, default=1000)
    parser.add_argument("--narrow-trials", type=_non_negative, default=300)
    parser.add_argument(
        "--workers",
        type=_positive,
        default=3,
        help="studies run at once (~0.4 GB RAM each)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--period", default=None, help="history to tune on (default from settings)"
    )
    parser.add_argument(
        "--resume",
        metavar="RUN_ID",
        help="continue a run from its checkpoints and data",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    settings = get_settings()
    run_id = args.resume or datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    for code in args.markets:
        market = MarketCode(code)
        snapshot = snapshot_path(settings.tuning_dir, run_id, code)
        if snapshot.exists():
            continue
        if args.resume:
            raise SystemExit(f"Cannot resume: {snapshot} does not exist")
        universe = (
            settings.train_universe_us
            if market == MarketCode.US
            else settings.train_universe_in
        )
        period = cast(Period, args.period or settings.train_period)
        frames = asyncio.run(load_feature_frames(universe, market, period, settings))
        if len(frames) < 2:
            raise SystemExit(f"Need at least 2 tickers with data, got {len(frames)}")
        _write_atomic(
            snapshot, pickle.dumps((frames, TrainingConfig.from_settings(settings)))
        )

    workers = min(args.workers, len(args.markets) * len(args.models))
    specs = [
        StudySpec(
            run_id=run_id,
            market=market,
            model=model,
            broad_trials=args.broad_trials,
            narrow_trials=args.narrow_trials,
            seed=args.seed,
            threads=max(1, ((os.cpu_count() or 1) - SPARE_THREADS) // workers),
            tuning_dir=settings.tuning_dir,
            log_dir=settings.tuning_log_dir,
        )
        for model in args.models
        for market in args.markets
    ]
    print(
        f"run {run_id}: {len(specs)} studies, logs in {settings.tuning_log_dir / run_id}",
        flush=True,
    )
    errors = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_lower_priority) as pool:
        futures = {pool.submit(run_study, s): s for s in specs}
        for future in as_completed(futures):
            s = futures[future]
            try:
                r = future.result()
            except Exception as exc:  # let the other studies finish
                errors += 1
                print(f"{s.market}/{s.model}: ERROR {exc!r}", flush=True)
                continue
            print(
                f"{s.market}/{s.model}: adopted={r['adopted']} ({r['reason']})",
                flush=True,
            )
    if errors:
        raise SystemExit(
            f"{errors} of {len(specs)} studies failed; continue with --resume {run_id}"
        )


if __name__ == "__main__":
    main()
