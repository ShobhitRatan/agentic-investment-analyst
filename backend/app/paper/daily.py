"""The daily job: score past decisions, record today's, save news, retrain monthly.

    python -m app.paper.daily                 # both markets
    python -m app.paper.daily --markets US --no-retrain

Runs after both markets have closed (scripts/schedule_daily.ps1 schedules it). No real orders are
placed. Each market is independent, and running twice on the same day changes nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from app.backtest.service import PPO
from app.backtest.strategies import vol_target
from app.config import BACKEND_DIR, Settings, get_settings
from app.data.markets import PROFILES, MarketCode
from app.data.service import MarketDataService
from app.data.universes import index_universe
from app.models.dataset import FEATURE_COLUMNS, model_features
from app.models.registry import ModelNotFoundError, ModelRegistry
from app.models.train import load_feature_frames
from app.models.vol_outlook import MIN_FEATURE_SHARE
from app.paper.news import label_new_headlines, save_headlines
from app.paper.scoring import review_challengers, score_decisions, score_vol_forecasts
from app.paper.store import PaperStore, open_store
from app.rl.data import sizing_rows

log = logging.getLogger(__name__)
FRAME_COLUMNS = ["open", "close", "macd", "macd_hist", *FEATURE_COLUMNS]
RETRAIN_DAYS = 28
MAX_CHALLENGERS = 3
CACHE_SECONDS = 6 * 3600


def last_closed_session(market: MarketCode, now: datetime) -> date:
    """The latest trading day whose close is in the past, so a half-finished bar is never used."""
    import pandas_market_calendars as mcal

    calendar = mcal.get_calendar(PROFILES[market].calendar)
    schedule = calendar.schedule(now.date() - pd.Timedelta(days=14), now.date() + pd.Timedelta(days=1))
    closed = schedule[schedule["market_close"] <= pd.Timestamp(now)]
    last: date = pd.Timestamp(closed.index[-1]).date()
    return last


def predict_vol(model: Any, frames: Mapping[str, pd.DataFrame], since: str) -> pd.Series:
    """P(volatility rises) per (date, ticker) from `since` on."""
    parts = []
    for symbol, frame in frames.items():
        x = model_features(frame.loc[since:])
        x = x[x.notna().mean(axis=1) >= MIN_FEATURE_SHARE]
        x.index = pd.MultiIndex.from_arrays([x.index, [symbol] * len(x)], names=["date", "ticker"])
        parts.append(x)
    return pd.Series(model.predict(pd.concat(parts))).sort_index()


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
    if not current:
        raise RuntimeError(f"no stock has data for {as_of}")
    model, vol_version = registry.load(market.value, "vol_outlook")
    agents = store.agents(market.value)
    p = predict_vol(model, current, min([a["since"] for a in agents] + [as_of]))
    today = p.xs(pd.Timestamp(as_of), level="date")
    store.write(
        "INSERT OR IGNORE INTO vol_forecasts VALUES (?, ?, ?, ?, ?, ?, NULL)",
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
        policy, _ = registry.load(market.value, PPO, agent["version"])
        # Replayed from the agent's first day because its position and drawdown are inputs.
        held = policy.positions(rows[dates >= pd.Timestamp(agent["since"])])
        targets[(PPO, agent["version"])] = held.xs(pd.Timestamp(as_of), level="date")
    return store.write(
        "INSERT OR IGNORE INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (market.value, as_of, s, strategy, version, float(t), now)
            for (strategy, version), series in targets.items()
            for s, t in series.items()
        ],
    )


def ensure_champion(store: PaperStore, registry: ModelRegistry, market: MarketCode, as_of: str) -> None:
    if any(a["role"] == "champion" for a in store.agents(market.value)):
        return
    version = registry.current_version(market.value, PPO) or registry.latest_version(market.value, PPO)
    if version is not None:
        store.set_role(market.value, version, "champion", as_of, "first agent")


def retrain_due(registry: ModelRegistry, market: MarketCode, now: datetime) -> bool:
    version = registry.latest_version(market.value, PPO)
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


async def run_market(settings: Settings, store: PaperStore, market: MarketCode, allow_retrain: bool) -> str:
    now = datetime.now(UTC)
    bulk = settings.model_copy(
        update={"data_dir": settings.bulk_data_dir, "cache_ttl_daily_seconds": CACHE_SECONDS}
    )
    symbols = index_universe(market)
    as_of = str(last_closed_session(market, now))
    frames = await load_feature_frames(symbols, market, "2y", bulk, FRAME_COLUMNS)
    frames = {s: f.loc[:as_of] for s, f in frames.items() if len(f.loc[:as_of])}
    registry = ModelRegistry(settings.model_dir, settings.model_reports_dir)
    score_decisions(store, market, frames)
    scored = score_vol_forecasts(store, market, frames)
    notes = review_challengers(store, market)
    try:
        ensure_champion(store, registry, market, as_of)
        written = record_decisions(store, registry, market, frames, as_of)
        notes.append(f"{as_of}: {written} decisions recorded, {scored} volatility forecasts scored")
    except ModelNotFoundError as exc:
        notes.append(f"no decisions: {exc}")
    new, failed = await save_headlines(
        store, MarketDataService(bulk), market, symbols, settings.data_dir
    )
    notes.append(f"{new} new headlines ({failed} stocks unavailable)")
    if allow_retrain and retrain_due(registry, market, now):
        try:
            notes.append(f"retrained: challenger {retrain(store, registry, market, as_of)}")
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            notes.append(f"retraining failed, the current agent stays: {exc}")
    return "; ".join(notes)


async def run(settings: Settings, markets: Sequence[MarketCode], allow_retrain: bool) -> int:
    store = open_store(settings)
    failures = 0
    try:
        for market in markets:
            try:
                note = await run_market(settings, store, market, allow_retrain)
            except Exception as exc:  # the other market should still run
                log.exception("%s failed", market.value)
                note, failures = f"FAILED: {exc}", failures + 1
            finished = datetime.now(UTC).isoformat(timespec="seconds")
            store.write("INSERT INTO runs (market, finished_at, note) VALUES (?, ?, ?)",
                        [(market.value, finished, note)])  # fmt: skip
            log.info("%s: %s", market.value, note)
        log.info(
            "%d headlines labeled",
            await label_new_headlines(store, settings, [m.value for m in markets]),
        )
    finally:
        store.close()
    return failures


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    codes = [m.value for m in MarketCode]
    parser.add_argument("--markets", nargs="+", choices=codes, default=codes)
    parser.add_argument("--no-retrain", action="store_true")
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
    markets = [MarketCode(m) for m in args.markets]
    raise SystemExit(asyncio.run(run(settings, markets, not args.no_retrain)))


if __name__ == "__main__":
    main()
