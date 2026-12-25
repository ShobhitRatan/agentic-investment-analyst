"""Turn recorded decisions into a track record, and decide when a challenger takes over."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from app.backtest.engine import run_backtest
from app.backtest.metrics import compute_metrics
from app.backtest.service import PPO
from app.data.markets import PROFILES, MarketCode, MarketProfile
from app.models.vol_outlook import vol_rise_label
from app.paper.store import PaperStore

EXECUTION_LAG = 2  # decided after the close of t, filled at the close of t+1, earns from t+2
TRIAL_SESSIONS = 60  # scored sessions a challenger needs before it is compared


def portfolio_history(
    decisions: pd.DataFrame, frames: Mapping[str, pd.DataFrame], profile: MarketProfile
) -> pd.DataFrame:
    """Daily net return and position of an equal-weight portfolio of the recorded targets.

    Days with no decision (the computer was off) keep the previous target, as a real account would.
    """
    parts = []
    for symbol, group in decisions.groupby("symbol"):
        if symbol not in frames:
            continue
        target = pd.Series(group["target"].to_numpy(), index=pd.DatetimeIndex(group["as_of"])).sort_index()
        close = frames[str(symbol)]["close"].loc[target.index[0] :]
        held = target.reindex(close.index, method="ffill")
        r = run_backtest(close, held, profile.round_trip_cost_bps, lag=EXECUTION_LAG)
        cash = (1 - r.position) * profile.risk_free_fallback / 252
        part = pd.DataFrame({"net": r.returns + cash, "position": r.position})
        parts.append(part.iloc[EXECUTION_LAG:])  # nothing can be earned before the first fill
    if not parts:
        return pd.DataFrame(columns=["net", "position"])
    return pd.concat(parts).groupby(level=0).mean()


def score_decisions(store: PaperStore, market: MarketCode, frames: Mapping[str, pd.DataFrame]) -> None:
    rows = pd.DataFrame(store.query("SELECT * FROM decisions WHERE market = ?", market.value))
    if rows.empty:
        return
    for (strategy, version), group in rows.groupby(["strategy", "version"]):
        history = portfolio_history(group, frames, PROFILES[market])
        store.write(
            "INSERT INTO performance VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (market, strategy, version, date) "
            "DO UPDATE SET net = excluded.net, position = excluded.position",
            [
                (market.value, strategy, version, str(pd.Timestamp(d).date()), float(net), float(position))
                for d, net, position in history[["net", "position"]].itertuples()
            ],
        )


def score_vol_forecasts(store: PaperStore, market: MarketCode, frames: Mapping[str, pd.DataFrame]) -> int:
    """Fill in outcomes that are now known (21 sessions later)."""
    open_rows = store.query(
        "SELECT as_of, symbol FROM vol_forecasts WHERE market = ? AND outcome IS NULL", market.value
    )
    labels = {s: vol_rise_label(frames[s]) for s in {r["symbol"] for r in open_rows} if s in frames}
    done = []
    for r in open_rows:
        value = labels[r["symbol"]].get(pd.Timestamp(r["as_of"])) if r["symbol"] in labels else None
        if value is not None and not np.isnan(value):
            done.append((int(value), market.value, r["as_of"], r["symbol"]))
    return store.write(
        "UPDATE vol_forecasts SET outcome = ? WHERE market = ? AND as_of = ? AND symbol = ?", done
    )


def returns_of(store: PaperStore, market: MarketCode, strategy: str, version: str) -> pd.Series:
    rows = store.query(
        "SELECT date, net FROM performance WHERE market = ? AND strategy = ? AND version = ? ORDER BY date",
        market.value, strategy, version,
    )  # fmt: skip
    return pd.Series([r["net"] for r in rows], index=pd.DatetimeIndex([r["date"] for r in rows]), dtype=float)


def review_challengers(store: PaperStore, market: MarketCode) -> list[str]:
    """After TRIAL_SESSIONS on the same days, the better of champion and challenger stays."""
    agents = store.agents(market.value)
    champion = next((a for a in agents if a["role"] == "champion"), None)
    notes = []
    rf = PROFILES[market].risk_free_fallback
    for challenger in (a for a in agents if a["role"] == "challenger"):
        if champion is None:
            break
        pair = [champion["version"], challenger["version"]]
        both = pd.concat({v: returns_of(store, market, PPO, v) for v in pair}, axis=1).dropna()
        if len(both) < TRIAL_SESSIONS:
            continue
        old, new = (compute_metrics(both[v], risk_free=rf).sharpe or 0.0 for v in pair)
        result = f"Sharpe {new:.2f} vs champion {old:.2f} over {len(both)} sessions"
        if new > old:
            store.set_role(market.value, champion["version"], "retired", champion["since"], f"lost: {result}")
            store.set_role(market.value, challenger["version"], "champion", challenger["since"], result)
            notes.append(f"{challenger['version']} is the new champion ({result})")
            champion = challenger
        else:
            store.set_role(market.value, challenger["version"], "retired", challenger["since"], result)
            notes.append(f"challenger {challenger['version']} retired ({result})")
    return notes


def vol_accuracy(store: PaperStore, market: MarketCode, min_confidence: float = 0.5) -> dict[str, Any]:
    rows = store.query(
        "SELECT p_rise, outcome FROM vol_forecasts WHERE market = ? AND outcome IS NOT NULL", market.value
    )
    kept = [r for r in rows if max(r["p_rise"], 1 - r["p_rise"]) >= min_confidence]
    right = sum((r["p_rise"] >= 0.5) == bool(r["outcome"]) for r in kept)
    return {"scored": len(kept), "accuracy": right / len(kept) if kept else None}
