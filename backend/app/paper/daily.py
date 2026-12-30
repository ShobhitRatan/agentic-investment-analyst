"""The daily job: score past decisions, record today's, save news, retrain monthly.

    python -m app.paper.daily                 # both markets
    python -m app.paper.daily --markets US --no-retrain

Runs after both markets have closed (scripts/schedule_daily.ps1 schedules it on Windows,
scripts/schedule_daily.sh on a Mac). No real orders are placed. Each market is independent, and running
twice on the same day changes nothing. With --skip-if-done, a second computer only fills in for the first.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from app.allocator.live import ALLOCATOR
from app.backtest.service import PPO
from app.backtest.strategies import vol_target
from app.config import BACKEND_DIR, Settings, get_settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.data.sessions import last_closed_session, session_before_last
from app.data.universes import index_universe
from app.funds.load import refresh_funds
from app.models.dataset import FEATURE_COLUMNS, model_features
from app.models.registry import ModelNotFoundError, ModelRegistry
from app.models.train import load_feature_frames
from app.models.vol_outlook import MIN_FEATURE_SHARE
from app.paper.models import claim_training, sync_models
from app.paper.news import label_new_headlines, save_headlines
from app.paper.publish import label_published, publish_reports
from app.paper.scoring import review_challengers, score_decisions, score_vol_forecasts
from app.paper.store import PaperStore, open_store
from app.portfolio.build import build_portfolio
from app.rl.data import sizing_rows

log = logging.getLogger(__name__)
MAX_NEW_CODES = 1000  # ticker lookups for new fund reports: about 5 minutes
FRAME_COLUMNS = ["open", "close", "macd", "macd_hist", *FEATURE_COLUMNS]
RETRAIN_DAYS = 28
MAX_CHALLENGERS = 3
CACHE_SECONDS = 2 * 3600  # shorter than the gap between runs, so a retry sees prices that came late
MIN_CURRENT_SHARE = 0.5  # of the stocks must have the day's close: a recorded day is never completed later


def predict_vol(model: Any, frames: Mapping[str, pd.DataFrame], since: str) -> pd.Series:
    """P(volatility rises) per (date, ticker) from `since` on."""
    parts = []
    for symbol, frame in frames.items():
        x = model_features(frame.loc[since:])
        x = x[x.notna().mean(axis=1) >= MIN_FEATURE_SHARE]
        x.index = pd.MultiIndex.from_arrays([x.index, [symbol] * len(x)], names=["date", "ticker"])
        parts.append(x)
    return pd.Series(model.predict(pd.concat(parts))).sort_index()


def enough_prices(frames: Mapping[str, pd.DataFrame], day: str) -> bool:
    have = sum(pd.Timestamp(day) in f.index for f in frames.values())
    return have >= max(MIN_CURRENT_SHARE * len(frames), 1)


def decision_day(market: MarketCode, now: datetime, frames: Mapping[str, pd.DataFrame]) -> str:
    """The latest finished trading day, or the one before it if its prices are not published yet."""
    latest, before = str(last_closed_session(market, now)), session_before_last(market, now)
    if before is not None and not enough_prices(frames, latest) and enough_prices(frames, str(before)):
        return str(before)
    return latest


def record_decisions(
    store: PaperStore,
    registry: ModelRegistry,
    market: MarketCode,
    frames: Mapping[str, pd.DataFrame],
    as_of: str,
) -> int:
    """Write today's vol forecasts and every strategy's targets. Existing rows are never changed."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    current = {s: f for s, f in frames.items() if str(f.index[-1].date()) == as_of}
    if not enough_prices(current, as_of) or len(current) < MIN_CURRENT_SHARE * len(frames):
        raise RuntimeError(f"only {len(current)} of {len(frames)} stocks have prices for {as_of} so far")
    model, vol_version = registry.load(market.value, "vol_outlook")
    # After a fallback to the day before, a new challenger may not have started yet.
    agents = [a for a in store.agents(market.value) if a["role"] == "champion" or a["since"] <= as_of]
    p = predict_vol(model, current, min([a["since"] for a in agents] + [as_of]))
    today = p.xs(pd.Timestamp(as_of), level="date")
    store.write(
        "INSERT INTO vol_forecasts VALUES (?, ?, ?, ?, ?, ?, NULL) ON CONFLICT DO NOTHING",
        [(market.value, as_of, s, vol_version, float(v), now) for s, v in today.items()],
    )
    symbols = list(today.index)
    targets: dict[tuple[str, str], pd.Series] = {
        ("buy_and_hold", ""): pd.Series(1.0, index=symbols),
        ("vol_target", ""): pd.Series({s: float(vol_target(current[s]).iloc[-1]) for s in symbols}),
    }
    rows = sizing_rows({s: current[s] for s in symbols}, p)
    dates = rows.index.get_level_values("date")
    for agent in agents:
        try:
            policy, _ = registry.load(market.value, PPO, agent["version"])
        except ModelNotFoundError:
            if agent["role"] == "champion":
                raise
            log.warning("%s: challenger %s is not on this computer", market.value, agent["version"])
            continue
        # Replayed from the agent's first day because its position and drawdown are inputs.
        held = policy.positions(rows[dates >= pd.Timestamp(min(agent["since"], as_of))])
        targets[(PPO, agent["version"])] = held.xs(pd.Timestamp(as_of), level="date")
    return store.write(
        "INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
        [
            (market.value, as_of, s, strategy, version, float(t), now)
            for (strategy, version), series in targets.items()
            for s, t in series.items()
        ],
    )


def already_done(store: PaperStore, market: MarketCode, as_of: str) -> bool:
    """Has any computer finished this market's job, with decisions, for this trading day?"""
    return bool(
        store.query(
            "SELECT id FROM job_runs WHERE market = ? AND note LIKE ? AND note NOT LIKE ? LIMIT 1",
            market.value, f"%{as_of}: % decisions recorded%", "FAILED%",
        )  # fmt: skip
    )


def ensure_champion(store: PaperStore, registry: ModelRegistry, market: MarketCode, as_of: str) -> None:
    if any(a["role"] == "champion" for a in store.agents(market.value)):
        return
    version = registry.current_version(market.value, PPO) or registry.latest_version(market.value, PPO)
    if version is not None:
        store.set_role(market.value, version, "champion", as_of, "first agent")


def retrain_due(registry: ModelRegistry, market: MarketCode, now: datetime, name: str = PPO) -> bool:
    version = registry.latest_version(market.value, name)
    if version is None:
        return True
    trained = datetime.strptime(version[:15], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
    return (now - trained).days >= RETRAIN_DAYS


def retrain(store: PaperStore, registry: ModelRegistry, market: MarketCode, as_of: str) -> str:
    """Train on the newest data; the result starts as a challenger from the next decision on."""
    before = registry.latest_version(market.value, PPO)
    command = [sys.executable, "-m", "app.rl.train", "--market", market.value, "--universe", "index"]
    subprocess.run([*command, "--workers", "2"], cwd=BACKEND_DIR, check=True)
    version = registry.latest_version(market.value, PPO)
    if version is None or version == before:
        raise RuntimeError("retraining produced no new agent")
    challengers = [a for a in store.agents(market.value) if a["role"] == "challenger"]
    for old in challengers[: max(len(challengers) - MAX_CHALLENGERS + 1, 0)]:
        store.set_role(market.value, old["version"], "retired", old["since"], "replaced by newer challengers")
    next_day = str((pd.Timestamp(as_of) + pd.offsets.BDay(1)).date())
    store.set_role(market.value, version, "challenger", next_day, "monthly retraining")
    return version


def retrain_portfolio_agent(registry: ModelRegistry, market: MarketCode) -> str:
    """Train and test the portfolio agent on the newest data. It replaces the current one only if it passes"""
    before = registry.current_version(market.value, ALLOCATOR)
    command = [sys.executable, "-m", "app.allocator.train", "--market", market.value, "--workers", "2"]
    subprocess.run(command, cwd=BACKEND_DIR, check=True)
    after = registry.current_version(market.value, ALLOCATOR)
    return (
        f"portfolio agent {after} is now in use"
        if after != before
        else "portfolio agent retrained, no change"
    )


def retrain_market(settings: Settings, store: PaperStore, market: MarketCode) -> str | None:
    """Monthly: train the agents that are due, unless another computer is already doing it."""
    registry = ModelRegistry(settings.model_dir, settings.model_reports_dir)
    sync_models(store, registry, market.value)  # another computer may have trained them already
    now, notes = datetime.now(UTC), []
    as_of = str(last_closed_session(market, now))
    if retrain_due(registry, market, now) and claim_training(store, market.value, PPO):
        try:
            notes.append(f"retrained: challenger {retrain(store, registry, market, as_of)}")
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            notes.append(f"retraining failed, the current agent stays: {exc}")
    if retrain_due(registry, market, now, ALLOCATOR) and claim_training(store, market.value, ALLOCATOR):
        try:
            notes.append(retrain_portfolio_agent(registry, market))
        except subprocess.CalledProcessError as exc:
            notes.append(f"training the portfolio agent failed, nothing changes: {exc}")
    if not notes:
        return None
    sync_models(store, registry, market.value)
    return "; ".join(notes)


def record_run(store: PaperStore, market: MarketCode, note: str) -> None:
    finished = datetime.now(UTC).isoformat(timespec="seconds")
    store.write("INSERT INTO job_runs (market, finished_at, note) VALUES (?, ?, ?)",
                [(market.value, finished, note)])  # fmt: skip
    log.info("%s: %s", market.value, note)


async def run_market(settings: Settings, store: PaperStore, market: MarketCode) -> str:
    now = datetime.now(UTC)
    bulk = settings.model_copy(
        update={"data_dir": settings.bulk_data_dir, "cache_ttl_daily_seconds": CACHE_SECONDS}
    )
    symbols = index_universe(market)
    latest = str(last_closed_session(market, now))
    frames = await load_feature_frames(symbols, market, "2y", bulk, FRAME_COLUMNS)
    as_of = decision_day(market, now, frames)
    frames = {s: f.loc[:as_of] for s, f in frames.items() if len(f.loc[:as_of])}
    registry = ModelRegistry(settings.model_dir, settings.model_reports_dir)
    try:
        synced = sync_models(store, registry, market.value)
    except Exception as exc:  # the agents already on this computer can still decide
        log.exception("%s: sharing agents failed", market.value)
        synced = f"sharing agents failed: {exc}"
    score_decisions(store, market, frames)
    scored = score_vol_forecasts(store, market, frames)
    notes = [synced] if synced else []
    notes += review_challengers(store, market)
    if as_of != latest:
        notes.append(f"prices for {latest} are not published yet, used {as_of}")
    try:
        ensure_champion(store, registry, market, as_of)
        written = record_decisions(store, registry, market, frames, as_of)
        notes.append(f"{as_of}: {written} decisions recorded, {scored} volatility forecasts scored")
    except ModelNotFoundError as exc:
        notes.append(f"no decisions: {exc}")
    try:
        notes.append(await build_portfolio(settings, store, market, as_of))
    except Exception as exc:  # the rest of the job does not depend on it
        log.exception("%s portfolio failed", market.value)
        notes.append(f"portfolio failed: {exc}")
    new, failed = await save_headlines(store, MarketDataService(bulk), market, symbols)
    notes.append(f"{new} new headlines ({failed} stocks unavailable)")
    return "; ".join(notes)


async def run(
    settings: Settings, markets: Sequence[MarketCode], allow_retrain: bool, skip_if_done: bool = False
) -> int:
    store = open_store(settings)
    failures = 0
    chosen = list(markets)
    try:
        if skip_if_done:
            now = datetime.now(UTC)
            done = [m for m in markets if already_done(store, m, str(last_closed_session(m, now)))]
            for market in done:
                log.info("%s: already done for the latest trading day", market.value)
            markets = [m for m in markets if m not in done]
        for market in markets:
            try:
                note = await run_market(settings, store, market)
            except Exception as exc:  # the other market should still run
                log.exception("%s failed", market.value)
                note, failures = f"FAILED: {exc}", failures + 1
            record_run(store, market, note)
        if markets:
            await finish(settings, store)
        # Last, because it can take hours: everything the site shows is saved by now.
        for market in chosen if allow_retrain else []:
            try:
                trained = retrain_market(settings, store, market)
            except Exception as exc:  # the other market should still be trained
                log.exception("%s retraining failed", market.value)
                trained, failures = f"retraining failed: {exc}", failures + 1
            if trained:
                record_run(store, market, trained)
    finally:
        store.close()
    return failures


async def finish(settings: Settings, store: PaperStore) -> None:
    """What the markets share: fund reports, headline labels and the watchlist reports."""
    try:
        log.info(await asyncio.to_thread(refresh_funds, settings, MAX_NEW_CODES))
    except Exception:  # the fund data only changes once a quarter; try again tomorrow
        log.exception("fund reports failed")
    log.info("%d watchlist headlines labeled", await label_published(store, settings))
    log.info("%d other headlines labeled", await label_new_headlines(store, settings))
    await publish(settings)


async def publish(settings: Settings) -> int:
    try:
        written, failed = await publish_reports(settings)
    except Exception:  # the track record must not depend on the reports
        log.exception("publishing reports failed")
        return 1
    log.info("%d reports published, %d failed", written, failed)
    return failed


async def publish_only(settings: Settings) -> int:
    store = open_store(settings)
    try:
        log.info("%d watchlist headlines labeled", await label_published(store, settings))
    finally:
        store.close()
    return await publish(settings)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    codes = [m.value for m in MarketCode]
    parser.add_argument("--markets", nargs="+", choices=codes, default=codes)
    parser.add_argument("--no-retrain", action="store_true")
    parser.add_argument(
        "--skip-if-done", action="store_true", help="skip markets another run has already finished"
    )
    parser.add_argument("--publish-only", action="store_true", help="only write the watchlist reports")
    args = parser.parse_args(argv)
    settings = get_settings()
    log_file = settings.data_dir / "logs" / "daily.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")],
    )
    for noisy in ("app.data.yahoo", "app.data.cleaning", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    if args.publish_only:
        raise SystemExit(asyncio.run(publish_only(settings)))
    markets = [MarketCode(m) for m in args.markets]
    raise SystemExit(asyncio.run(run(settings, markets, not args.no_retrain, args.skip_if_done)))


if __name__ == "__main__":
    main()
