"""Train and test the PPO position-sizing agent for one market.

    python -m app.rl.train --market US
    python -m app.rl.train --market US --universe index   # S&P 500 / Nifty 500 members
    python -m app.rl.train --market IN --no-promote

The agent does not predict prices. Each day it sees the volatility outlook, trend, momentum and its
own position, and picks how much of a stock to hold: 0, 25, 50, 75 or 100%.

Walk-forward test: for each of the last --test-years, several copies (random seeds) are trained only
on earlier dates and trade that year; their average position is compared, after costs, with
buy-and-hold and with the simple volatility-target rule. Then a final policy is trained on all data.
Run again as new data arrives: a new policy is promoted only if it passes the gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from app.backtest.service import PPO, PPO_POSITIONS_FILE
from app.config import Settings, get_settings
from app.data.markets import PROFILES, MarketCode
from app.data.universes import LARGE_UNIVERSE, index_universe
from app.models.dataset import FEATURE_COLUMNS
from app.models.registry import ModelRegistry
from app.models.train import load_feature_frames
from app.rl.data import MARKET_FEATURES, Scaler, out_of_sample_vol_outlook, sizing_rows
from app.rl.evaluation import compare, ppo_gate
from app.rl.policy import Layers, SizingPolicy
from app.rl.simulator import Economics
from app.schemas.market import Period

log = logging.getLogger(__name__)
FRAME_COLUMNS = ["close", "macd", "macd_hist", *FEATURE_COLUMNS]
BACKTEST_COLUMNS = ["close", "hv_20"]
MIN_SESSIONS = 2000  # about 8 years, so every stock is in both the training and the test years


# Chosen before looking at any test result. app.rl.tune searches for better ones.
DEFAULT_PARAMS: dict[str, Any] = {
    "steps": 500_000,
    "learning_rate": 3e-4,
    "horizon_days": 20.0,
    "gae_lambda": 0.9,
    "ent_coef": 0.01,
    "clip_range": 0.2,
    "n_epochs": 5,
    "n_steps": 256,
    "batch_size": 1024,
    "width": 64,
    "depth": 2,
    "risk_aversion": 3.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "lr_decay": 0,
}


@dataclass
class Prepared:
    """Everything training needs for one market; the same for every parameter setting."""

    market: MarketCode
    rows: pd.DataFrame
    closes: dict[str, pd.DataFrame]  # what the backtests need: close and realized volatility
    blocks: list[pd.DatetimeIndex]  # consecutive years with out-of-sample volatility outlooks


def ppo_params_path(tuning_dir: Path, market: str) -> Path:
    return tuning_dir / f"{market}_ppo_params.json"


def load_ppo_params(tuning_dir: Path, market: str) -> dict[str, Any]:
    """Tuned parameters if app.rl.tune adopted some for this market, else the defaults."""
    path = ppo_params_path(tuning_dir, market)
    if path.exists():
        result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if result["adopted"]:
            return {**DEFAULT_PARAMS, **result["params"]}
    return dict(DEFAULT_PARAMS)


def _train(rows: pd.DataFrame, scaler: Scaler, econ: Economics, seed: int, params: dict[str, Any]) -> Layers:
    from app.rl.ppo import train_network  # imports PyTorch; only the worker processes need it

    return train_network(rows, scaler, econ, seed, params)


async def load_universe(universe: str, market: MarketCode, settings: Settings) -> dict[str, pd.DataFrame]:
    """Daily feature frames of the default, large or index stock list, without short histories."""
    if universe == "index":  # ~800 stocks: cached outside the project
        tickers = index_universe(market)
        settings = settings.model_copy(update={"data_dir": settings.bulk_data_dir})
    elif universe == "large":
        tickers = LARGE_UNIVERSE[market]
    else:
        tickers = settings.train_universe_us if market == MarketCode.US else settings.train_universe_in
    period = cast(Period, settings.train_period)
    frames = await load_feature_frames(tickers, market, period, settings, FRAME_COLUMNS)
    short = sorted(t for t, f in frames.items() if len(f) < MIN_SESSIONS)
    if short:
        log.warning("skipping stocks with under %d sessions: %s", MIN_SESSIONS, ", ".join(short))
    return {t: f for t, f in frames.items() if t not in short}


def prepare(market: MarketCode, frames: dict[str, pd.DataFrame]) -> Prepared:
    log.info("[%s] out-of-sample volatility outlook", market)
    p_rise, blocks = out_of_sample_vol_outlook(frames)
    closes = {t: f[BACKTEST_COLUMNS] for t, f in frames.items()}
    return Prepared(market, sizing_rows(frames, p_rise), closes, list(blocks))


def training_rows(rows: pd.DataFrame, before: pd.Timestamp | None) -> pd.DataFrame:
    """Rows whose next-day return is known before `before` (all rows if None)."""
    if before is None:
        return rows
    dates = pd.DatetimeIndex(rows.index.get_level_values("date"))
    earlier = dates[dates < before]
    return rows[dates < earlier.max()]  # the last earlier date earns the first test day's return


def walk_forward(
    p: Prepared, test_years: int, seeds: int, params: dict[str, Any], workers: int, final_policy: bool = True
) -> tuple[SizingPolicy | None, pd.DataFrame, dict[str, Any]]:
    """Test on the last `test_years`; with `final_policy`, also train a policy on all data."""
    profile = PROFILES[p.market]
    econ = Economics(profile.round_trip_cost_bps, profile.risk_free_fallback)
    if len(p.blocks) <= test_years:
        raise ValueError(f"Only {len(p.blocks)} yearly blocks of data for {test_years} test years")
    periods = p.blocks[-test_years:]
    cutoffs: list[pd.Timestamp | None] = [b[0] for b in periods]
    if final_policy:
        cutoffs.append(None)  # all data
    train_sets = [training_rows(p.rows, c) for c in cutoffs]
    scalers = [Scaler.fit(t) for t in train_sets]
    log.info("[%s] training %d networks of %d steps", p.market, len(cutoffs) * seeds, params["steps"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            [pool.submit(_train, t, sc, econ, seed, params) for seed in range(seeds)]
            for t, sc in zip(train_sets, scalers, strict=True)
        ]
        policies = [
            SizingPolicy([j.result() for j in group], sc, econ)
            for group, sc in zip(jobs, scalers, strict=True)
        ]
    dates = pd.DatetimeIndex(p.rows.index.get_level_values("date"))
    members = pd.concat(
        [
            policy.member_positions(p.rows[dates.isin(period)])
            for policy, period in zip(policies, periods, strict=False)
        ]
    ).sort_index()
    metrics = compare(members.mean(axis=1), members, p.closes, periods, profile)
    return (policies[-1] if final_policy else None), members, metrics


def _report(metrics: dict[str, Any]) -> str:
    lines = [
        f"  test {metrics['test_start']} -> {metrics['test_end']}, {metrics['cost_bps']:g} bps round trip",
        f"  {'strategy':14}{'Sharpe':>8}{'CAGR':>8}{'vol':>7}{'max DD':>8}{'held':>6}{'turnover':>9}  years",
    ]
    for name, m in metrics["strategies"].items():
        years = " ".join(f"{x:+.2f}" for x in m["sharpe_by_period"])
        lines.append(
            f"  {name:14}{m['sharpe']:8.2f}{m['cagr']:8.1%}{m['volatility']:7.1%}{m['max_drawdown']:8.1%}"
            f"{m['exposure']:6.0%}{m['turnover']:9.1f}  {years}"
        )
    lines.append("  Sharpe by seed: " + " ".join(f"{x:.2f}" for x in metrics["seed_sharpes"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--market", choices=[m.value for m in MarketCode], required=True)
    parser.add_argument("--universe", choices=["default", "large", "index"], default="default")
    parser.add_argument("--test-years", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, help="override the training steps per network")
    parser.add_argument("--workers", type=int, default=4, help="networks trained at once (~0.4 GB RAM each)")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = get_settings()
    market = MarketCode(args.market)
    params = load_ppo_params(settings.tuning_dir, market.value)
    if args.steps:
        params["steps"] = args.steps
    prepared = prepare(market, asyncio.run(load_universe(args.universe, market, settings)))
    policy, members, metrics = walk_forward(prepared, args.test_years, args.seeds, params, args.workers)
    ok, reason = ppo_gate(metrics)
    registry = ModelRegistry(settings.model_dir, settings.model_reports_dir)
    meta = {
        "tickers": sorted(prepared.closes),
        "features": MARKET_FEATURES,
        "seeds": args.seeds,
        "params": params,
        "gate": reason,
    }
    version = registry.save(market, PPO, policy, metrics, meta)
    positions = pd.DataFrame({"position": members.mean(axis=1).astype(np.float64)})
    registry.save_frame(market, PPO, version, PPO_POSITIONS_FILE, positions)
    if ok and not args.no_promote:
        registry.promote(market, PPO, version)
    print(f"Market {market.value}: {PPO} v{version} passed={ok} ({reason})")
    print(_report(json.loads(json.dumps(metrics))))


if __name__ == "__main__":
    main()
