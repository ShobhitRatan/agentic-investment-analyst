"""Paper-trading track record endpoint (read only; the daily job writes the data)."""

from __future__ import annotations

from typing import cast

import pandas as pd
from fastapi import APIRouter, Request

from app.backtest.metrics import compute_metrics, drawdown, equity_curve
from app.backtest.service import PPO
from app.config import Settings
from app.data.markets import PROFILES, MarketCode
from app.paper.scoring import TRIAL_SESSIONS, returns_of, vol_accuracy
from app.paper.store import PaperStore, open_store
from app.schemas.paper import PaperAgentOut, PaperStrategyOut, PaperTrackRecord, VolTrackOut

router = APIRouter(prefix="/api/paper", tags=["paper"])


def _strategies(store: PaperStore, market: MarketCode) -> tuple[list[pd.Timestamp], list[PaperStrategyOut]]:
    champion = next((a["version"] for a in store.agents(market.value) if a["role"] == "champion"), None)
    wanted = [
        (PPO, champion, "PPO agent"),
        ("buy_and_hold", "", "Buy and hold"),
        ("vol_target", "", "Volatility rule"),
    ]
    found = {}
    for key, version, label in wanted:
        if version is not None:
            returns = returns_of(store, market, key, version)
            if len(returns):
                found[key] = (label, version, returns)
    if not found:
        return [], []
    # Compare over the champion's own dates, so every line covers the same days.
    dates = found.get(PPO, next(iter(found.values())))[2].index
    out = []
    for key, (label, version, returns) in found.items():
        r = returns.reindex(dates).fillna(0.0)
        positions = store.query(
            "SELECT AVG(position) AS x FROM performance WHERE market = ? AND strategy = ? AND version = ? "
            "AND date >= ?", market.value, key, version, str(dates[0].date()),
        )  # fmt: skip
        m = compute_metrics(r, risk_free=PROFILES[market].risk_free_fallback)
        equity = equity_curve(r)
        out.append(
            PaperStrategyOut(
                key=key,
                label=label,
                equity=equity.tolist(),
                drawdown=drawdown(equity).tolist(),
                total_return=m.total_return,
                sharpe=m.sharpe if len(r) >= TRIAL_SESSIONS else None,
                max_drawdown=m.max_drawdown,
                exposure=float(positions[0]["x"] or 0.0),
            )
        )
    return list(dates), out


@router.get("/{market}", response_model=PaperTrackRecord)
def track_record(market: MarketCode, request: Request) -> PaperTrackRecord:
    store = open_store(cast(Settings, request.app.state.settings))
    try:
        m = market.value
        d = store.query(
            "SELECT MIN(as_of) AS first, MAX(as_of) AS last, COUNT(DISTINCT symbol) AS stocks "
            "FROM decisions WHERE market = ?", m,
        )[0]  # fmt: skip
        run = store.query("SELECT * FROM job_runs WHERE market = ? ORDER BY id DESC LIMIT 1", m)
        news = store.query(
            "SELECT COUNT(*) AS n, COUNT(score) AS scored FROM headlines WHERE market = ?", m
        )[0]
        recorded = store.query("SELECT COUNT(*) AS n FROM vol_forecasts WHERE market = ?", m)[0]["n"]
        everything, confident = vol_accuracy(store, market), vol_accuracy(store, market, 0.8)
        dates, strategies = _strategies(store, market)
        return PaperTrackRecord(
            market=m,
            first_decision=d["first"],
            last_decision=d["last"],
            last_run=run[0]["finished_at"] if run else None,
            last_run_note=run[0]["note"] if run else None,
            stocks=d["stocks"],
            dates=[x.date() for x in dates],
            strategies=strategies,
            agents=[
                PaperAgentOut(version=a["version"], role=a["role"], since=a["since"], note=a["note"])
                for a in store.agents(m)
            ],
            volatility=VolTrackOut(
                recorded=recorded,
                scored=everything["scored"],
                accuracy=everything["accuracy"],
                confident_scored=confident["scored"],
                confident_accuracy=confident["accuracy"],
            ),
            headlines_saved=news["n"],
            headlines_labeled=news["scored"],
            min_sessions=TRIAL_SESSIONS,
        )
    finally:
        store.close()
