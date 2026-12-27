"""Portfolio endpoint: saved ranking + risk setting + the user's own stocks -> holdings."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, cast

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query, Request

from app.agents.tools import RISK_PARAMS
from app.config import Settings
from app.data.markets import PROFILES, InvalidTickerError, MarketCode, resolve_ticker
from app.data.provider import DataNotFoundError, ProviderUnavailableError
from app.data.service import MarketDataService
from app.data.universes import names_of
from app.funds.store import FundStore
from app.paper.store import open_store
from app.portfolio.picker import MIN_SESSIONS, Weights, saved_order, saved_picks, size
from app.schemas.analysis import RiskProfile
from app.schemas.portfolio import Holding, PortfolioBacktest, PortfolioOut, PortfolioSeries
from app.schemas.screen import Screen
from app.screen.store import ScreenStore

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])

MAX_ADDED = 20
MIN_ADDED_SESSIONS = 60  # fewer prices say too little about how much a stock swings
Symbols = Annotated[list[str], Query(max_length=60)]


def _load(settings: Settings, market: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    store = open_store(settings)
    try:
        return store.latest_ranking(market), store.portfolio_test(market)
    finally:
        store.close()


def _fund_counts(settings: Settings, market: MarketCode, symbols: list[str]) -> dict[str, int]:
    if market is MarketCode.IN:
        return {}
    try:
        store = FundStore(settings)
        try:
            return store.holder_counts(symbols) if store.quarters() else {}
        finally:
            store.close()
    except Exception:  # extra information: the portfolio works without it
        log.exception("fund counts unavailable")
        return {}


def load_screens(settings: Settings, symbols: list[str]) -> dict[str, Screen]:
    try:
        store = ScreenStore(settings)
        try:
            return store.latest(symbols)
        finally:
            store.close()
    except Exception:  # extra information: the pages work without it
        log.exception("screens unavailable")
        return {}


async def _added(
    service: MarketDataService, symbol: str, market: MarketCode, dates: pd.DatetimeIndex
) -> tuple[dict[str, Any] | None, str]:
    """(candidate-like entry, problem)."""
    try:
        close = (await service.get_history(symbol, "2y", "1d", market)).series.frame["close"]
    except (InvalidTickerError, DataNotFoundError):
        return None, "not found"
    except ProviderUnavailableError:
        return None, "prices are unavailable right now, try again later"
    try:
        facts = await service.get_fundamentals(symbol, market)
    except Exception:  # only the name comes from here; the ticker is shown instead
        facts = None
    close = close.loc[: dates[-1]]
    if len(close) < MIN_ADDED_SESSIONS:
        return None, f"only {len(close)} trading days of prices, {MIN_ADDED_SESSIONS} needed"
    returns = close.pct_change().reindex(dates)
    full = len(close) >= MIN_SESSIONS
    return {
        "symbol": symbol,
        "name": facts.name if facts else None,
        "sector": None,
        "close": float(close.iloc[-1]),
        "momentum": float(close.iloc[-22] / close.iloc[-MIN_SESSIONS] - 1) if full else None,
        "volatility": float(close.pct_change().iloc[-252:].std() * np.sqrt(252)),
        "returns": returns.tolist(),
    }, ""


def _backtest(saved: dict[str, Any] | None, risk: str) -> PortfolioBacktest | None:
    if saved is None:
        return None
    lines = ((risk, "portfolio", "This portfolio"), ("equal_weight", "equal_weight", "Every stock equally"),
             ("index", "index", "Market index"))  # fmt: skip
    return PortfolioBacktest(
        start=saved["start"],
        split=saved["split"],
        end=saved["end"],
        dates=saved["dates"],
        series=[
            PortfolioSeries(key=key, label=label, equity=saved["equity"][run], unseen=saved["unseen"][run],
                            earlier=saved["earlier"][run])
            for run, key, label in lines
        ],
    )  # fmt: skip


@router.get("/{market}", response_model=PortfolioOut)
async def get_portfolio(
    market: MarketCode,
    request: Request,
    risk_profile: RiskProfile = "moderate",
    add: Symbols = [],  # noqa: B006
    remove: Symbols = [],  # noqa: B006
) -> PortfolioOut:
    settings = cast(Settings, request.app.state.settings)
    service = cast(MarketDataService, request.app.state.market_service)
    ranking, tested = await asyncio.to_thread(_load, settings, market.value)
    params = RISK_PARAMS[risk_profile]
    out = PortfolioOut(
        market=market.value,
        risk_profile=risk_profile,
        currency_symbol=PROFILES[market].currency_symbol,
        as_of=ranking["as_of"] if ranking else None,
        target_volatility=params.target_vol,
        max_position=params.max_position,
        backtest=_backtest(tested, risk_profile),
    )
    if ranking is None:
        return out

    ranked: dict[str, dict[str, Any]] = {c["symbol"]: c for c in ranking["candidates"]}
    best, invested = saved_order(ranking, risk_profile)
    order = {symbol: i + 1 for i, symbol in enumerate(best)}
    dates = pd.DatetimeIndex(ranking["dates"])
    wanted: list[str] = []
    for raw in dict.fromkeys(add):
        try:
            ticker = resolve_ticker(raw, market)
        except InvalidTickerError:
            out.problems[raw] = f"not a stock on the {PROFILES[market].name} market"
            continue
        if len(wanted) == MAX_ADDED:
            out.problems[raw] = f"at most {MAX_ADDED} stocks can be added"
        elif ticker.symbol not in wanted and ticker.symbol not in remove:
            wanted.append(ticker.symbol)

    outside = [s for s in wanted if s not in ranked]
    fetched = await asyncio.gather(*(_added(service, s, market, dates) for s in outside))
    stocks = dict(ranked)
    for symbol, (entry, problem) in zip(outside, fetched, strict=True):
        if entry is None:
            out.problems[symbol] = problem
        else:
            stocks[symbol] = entry

    picks = saved_picks(ranking, risk_profile, remove)
    chosen = picks + [s for s in wanted if s in stocks and s not in picks]
    returns = pd.DataFrame({s: stocks[s]["returns"] for s in chosen}, index=dates, dtype=float)
    if not chosen:
        return out
    weights = size(returns, chosen, risk_profile)
    weights = Weights(weights.stocks * invested, weights.volatility * invested)
    out.method = "agent" if risk_profile in ranking.get("agent", {}) else "rules"
    out.ranked_from = ranking["ranked_from"]
    out.cash = max(weights.cash, 0.0)
    out.expected_volatility = weights.volatility
    names = names_of(market)
    funds = await asyncio.to_thread(_fund_counts, settings, market, chosen)
    screens = await asyncio.to_thread(load_screens, settings, chosen)
    out.holdings = [
        Holding(
            **{k: stocks[s][k] for k in ("symbol", "sector", "close", "momentum", "volatility")},
            name=names.get(s) or stocks[s].get("name"),
            weight=float(weights.stocks[s]),
            rank=order.get(s),
            funds=funds.get(s),
            added=s in wanted,
            screen=screens[s].brief() if s in screens else None,
        )
        for s in weights.stocks.sort_values(ascending=False, kind="stable").index
    ]
    return out
