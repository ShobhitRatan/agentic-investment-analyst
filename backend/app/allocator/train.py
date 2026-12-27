"""Train and test the portfolio agent for one market.

    python -m app.allocator.train --market US
    python -m app.allocator.train --market IN --seeds 3 --workers 1

Test: for each of the last --test-years, several copies (random seeds) learn from earlier days only and
run that year's portfolios. The result is compared, after costs and per risk level, with the fixed rule it
starts from, with the same amount of every stock, and with the market index. A risk level passes only if
the agent has the best Sharpe ratio of the four overall, beats each of the others in most years, and its
lead over the rule is unlikely to be luck: most copies beat it, and so do most reshuffled histories.
A final agent is then trained on all days. Run again as new data arrives.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.allocator.live import ALLOCATOR, DAILY_FILE
from app.allocator.panel import ACTIONS, RISKS, SIGNALS, Panel, build_panel, portfolio
from app.allocator.policy import AllocatorPolicy, StateScaler
from app.backtest.metrics import compute_metrics
from app.config import Settings, get_settings
from app.data.markets import PROFILES, MarketCode, MarketProfile
from app.data.universes import sectors_of
from app.models.registry import ModelRegistry
from app.portfolio.backtest import Chooser, everything, simulate
from app.portfolio.build import load_history
from app.portfolio.picker import MIN_SESSIONS
from app.rl.policy import Layers

log = logging.getLogger(__name__)
WARM_UP = MIN_SESSIONS + 126  # sessions before the market state is known well enough to learn from
YEAR = 252
RIVALS = ("rule", "equal_weight", "index")
MIN_CONFIDENCE = 0.9  # share of reshuffled histories in which the agent still beats the rule
MIN_COPIES = 0.8  # share of the separately trained copies that beat the rule

# Chosen before looking at any test result.
DEFAULT_PARAMS: dict[str, Any] = {
    "steps": 100_000,
    "learning_rate": 3e-4,
    "horizon_days": 210.0,  # how far ahead rewards count
    "every": "M",  # decide monthly (M), weekly (W) or daily (D)
    "gae_lambda": 0.9,
    "ent_coef": 0.0,
    "clip_range": 0.2,
    "n_epochs": 5,
    "n_steps": 128,
    "batch_size": 256,
    "width": 32,
    "depth": 2,
    "log_std_init": -1.0,
}


@dataclass(frozen=True)
class Fold:
    start: int  # first test day; training returns end before it
    stop: int


def folds(days: int, test_years: int) -> list[Fold]:
    starts = [days - YEAR * k for k in range(test_years, 0, -1)]
    if starts[0] - WARM_UP < 2 * YEAR:
        raise ValueError(f"{days} sessions are too few for {test_years} test years")
    return [Fold(s, s + YEAR) for s in starts]


def _train(
    panel: Panel, last: int, profile: MarketProfile, seed: int, params: dict[str, Any]
) -> tuple[Layers, float]:
    from app.allocator.ppo import train_network  # imports PyTorch; only the worker processes need it

    began = time.monotonic()
    return train_network(panel, WARM_UP, last, profile, seed, params), time.monotonic() - began


def agent_chooser(panel: Panel, policies: Sequence[tuple[int, AllocatorPolicy]], risk: str) -> Chooser:
    """Decides with the latest policy trained before the decision day; the fixed rule before the first one."""
    previous = np.zeros(ACTIONS)

    def choose(close: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
        nonlocal previous
        t = len(close) - 1
        ready = [p for start, p in policies if start <= t]
        previous = ready[-1].act(panel.state[t], risk, previous) if ready else np.zeros(ACTIONS)
        weights = portfolio(panel, t, previous, risk)
        held = np.flatnonzero(weights)
        return pd.Series(weights[held], index=[panel.symbols[i] for i in held])

    return choose


def compare(runs: dict[str, pd.Series], profile: MarketProfile) -> dict[str, Any]:
    """Results of each strategy over the test days, whole and per test year."""
    out: dict[str, Any] = {}
    for name, r in runs.items():
        years = [r.iloc[i : i + YEAR] for i in range(0, len(r), YEAR)]
        full = compute_metrics(r, risk_free=profile.risk_free_fallback).to_dict()
        out[name] = {k: full[k] for k in ("cagr", "sharpe", "volatility", "max_drawdown")}
        out[name]["years"] = [
            compute_metrics(y, risk_free=profile.risk_free_fallback).sharpe or 0.0 for y in years
        ]
    return out


def confidence(mine: pd.Series, theirs: pd.Series, samples: int = 2000, block: int = 21) -> float:
    """How often `mine` has the higher Sharpe ratio when months of the shared history are redrawn."""
    both = np.column_stack([mine, theirs])
    rng = np.random.default_rng(0)
    starts = rng.integers(len(both) - block + 1, size=(samples, len(both) // block))
    drawn = both[(starts[:, :, None] + np.arange(block)).reshape(samples, -1)]
    sharpe = drawn.mean(axis=1) / drawn.std(axis=1)
    return float((sharpe[:, 0] > sharpe[:, 1]).mean())


def gate(results: dict[str, Any], sure: float, copies: Sequence[float]) -> tuple[bool, str]:
    mine = results["agent"]
    for rival in RIVALS:
        theirs = results[rival]
        if (mine["sharpe"] or 0.0) <= (theirs["sharpe"] or 0.0):
            return False, f"Sharpe {mine['sharpe']:.2f} does not beat {rival} {theirs['sharpe']:.2f}"
        wins = sum(a > b for a, b in zip(mine["years"], theirs["years"], strict=True))
        if wins * 2 <= len(mine["years"]):
            return False, f"beat {rival} in only {wins} of {len(mine['years'])} years"
    better = sum(c > (results["rule"]["sharpe"] or 0.0) for c in copies)
    if better < MIN_COPIES * len(copies):
        return False, f"only {better} of {len(copies)} copies beat the rule"
    if sure < MIN_CONFIDENCE:
        return False, f"the lead over the rule holds in only {sure:.0%} of reshuffled histories"
    return True, f"best overall and in most years; the lead holds in {sure:.0%} of reshuffled histories"


def walk_forward(
    close: pd.DataFrame, index: pd.Series, market: MarketCode, *, test_years: int, seeds: int, workers: int,
    params: dict[str, Any],
) -> tuple[AllocatorPolicy, dict[str, Any], pd.DataFrame]:  # fmt: skip
    profile = PROFILES[market]
    panel = build_panel(close, sectors_of(market))
    days = len(panel.dates)
    plan = folds(days, test_years)
    ends = [f.start for f in plan] + [days]
    log.info("%d networks of %d steps", len(ends) * seeds, params["steps"])
    networks: dict[int, list[Layers]] = {e: [] for e in ends}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(e, s, pool.submit(_train, panel, e, profile, s, params)) for e in ends for s in range(seeds)]
        for end, seed, job in jobs:
            layers, seconds = job.result()
            networks[end].append(layers)
            log.info("trained to %s seed %d in %.0fs", panel.dates[end - 1].date(), seed, seconds)
    policies = [
        (e, AllocatorPolicy(networks[e], StateScaler.fit(panel.state[WARM_UP : e - 1]))) for e in ends
    ]
    test_days = panel.dates[plan[0].start :]
    shared = {
        "equal_weight": simulate(close, profile, everything),
        "index": index.pct_change(fill_method=None),
    }
    metrics: dict[str, Any] = {
        "test_start": str(test_days[0].date()),
        "test_end": str(test_days[-1].date()),
        "cost_bps": profile.round_trip_cost_bps,
        "risks": {},
    }
    daily: dict[str, pd.Series] = {}
    for risk in RISKS:
        runs = {
            "agent": simulate(close, profile, agent_chooser(panel, policies[:-1], risk), params["every"]),
            "rule": simulate(close, profile, agent_chooser(panel, [], risk)),
            **shared,
        }
        runs = {k: r.reindex(test_days).fillna(0.0) for k, r in runs.items()}
        daily[risk] = runs["agent"]
        results = compare(runs, profile)
        singles = [
            [(e, AllocatorPolicy([p.networks[s]], p.scaler)) for e, p in policies[:-1]] for s in range(seeds)
        ]
        members = [
            simulate(
                close, profile,
                agent_chooser(panel, single, risk),
                params["every"],
            ).reindex(test_days)
            for single in singles
        ]  # fmt: skip
        copies = [
            compute_metrics(m.fillna(0.0), risk_free=profile.risk_free_fallback).sharpe or 0.0
            for m in members
        ]
        cash = profile.risk_free_fallback / YEAR
        sure = confidence(runs["agent"] - cash, runs["rule"] - cash)
        ok, reason = gate(results, sure, copies)
        metrics["risks"][risk] = {
            "passed": ok,
            "reason": reason,
            "strategies": results,
            "seed_sharpes": copies,
            "confidence": sure,
            "latest_action": dict(
                zip([*SIGNALS, "cash"], policies[-1][1].act(panel.state[-1], risk).tolist(), strict=True)
            ),
        }
    return policies[-1][1], metrics, pd.DataFrame(daily)


def report(metrics: dict[str, Any]) -> str:
    lines = [f"test {metrics['test_start']} to {metrics['test_end']}, {metrics['cost_bps']:g} bps round trip"]
    for risk, r in metrics["risks"].items():
        lines.append(f"{risk}: passed={r['passed']} ({r['reason']})")
        for name, m in r["strategies"].items():
            years = " ".join(f"{y:+.2f}" for y in m["years"])
            lines.append(
                f"  {name:13} Sharpe {m['sharpe']:5.2f}  per year {m['cagr']:6.1%}  "
                f"volatility {m['volatility']:5.1%}  worst drop {m['max_drawdown']:6.1%}  years {years}"
            )
        lines.append(
            "  Sharpe by seed "
            + " ".join(f"{s:.2f}" for s in r["seed_sharpes"])
            + f"  lead over the rule holds in {r['confidence']:.0%}"
        )
        lines.append("  action now " + " ".join(f"{k}={v:+.2f}" for k, v in r["latest_action"].items()))
    return "\n".join(lines)


def save(settings: Settings, market: MarketCode, policy: AllocatorPolicy, metrics: dict[str, Any],
         daily: pd.DataFrame,         meta: dict[str, Any], promote: bool) -> str:  # fmt: skip
    """Save the agent; it becomes the current one if at least one risk level passed."""
    registry = ModelRegistry(settings.model_dir, settings.model_reports_dir)
    version = registry.save(market.value, ALLOCATOR, policy, metrics, meta)
    registry.save_frame(market.value, ALLOCATOR, version, DAILY_FILE, daily)
    if promote and any(r["passed"] for r in metrics["risks"].values()):
        registry.promote(market.value, ALLOCATOR, version)
    return version


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--market", choices=[m.value for m in MarketCode], required=True)
    parser.add_argument("--test-years", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=DEFAULT_PARAMS["steps"])
    parser.add_argument(
        "--every", choices=["M", "W", "D"], default=DEFAULT_PARAMS["every"], help="how often it decides"
    )
    parser.add_argument("--workers", type=int, default=2, help="networks trained at once (~0.5 GB RAM each)")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("app.data.yahoo", "app.data.cleaning", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    settings, market = get_settings(), MarketCode(args.market)
    params = {**DEFAULT_PARAMS, "steps": args.steps, "every": args.every}
    close, index = asyncio.run(load_history(settings, market))
    log.info(
        "%s: %d stocks, %s to %s", market.value, close.shape[1], close.index[0].date(), close.index[-1].date()
    )
    policy, metrics, daily = walk_forward(
        close,
        index,
        market,
        test_years=args.test_years,
        seeds=args.seeds,
        workers=args.workers,
        params=params,
    )
    meta = {"params": params, "seeds": args.seeds, "stocks": close.shape[1]}
    log.info(
        "saved version %s\n%s",
        save(settings, market, policy, metrics, daily, meta, not args.no_promote),
        report(metrics),
    )


if __name__ == "__main__":
    main()
