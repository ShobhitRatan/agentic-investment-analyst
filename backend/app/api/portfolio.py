"""Suggested portfolio for the current market and risk setting."""

from __future__ import annotations

import csv
import re
from typing import Annotated, cast

from fastapi import APIRouter, Query, Request

from app.config import Settings
from app.data.markets import PROFILES, MarketCode
from app.data.service import MarketDataService
from app.data.thirteenf import fund_counts, peek_book
from app.data.universes import UNIVERSE_DIR, index_universe
from app.portfolio.prices import load_closes
from app.portfolio.suggest import RULES, build_portfolio

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])


def _sectors(market: MarketCode) -> dict[str, str]:
    with (UNIVERSE_DIR / f"{market.value}.csv").open(encoding="utf-8", newline="") as handle:
        return {row["symbol"]: row["sector"] for row in csv.DictReader(handle) if not row["excluded"]}


def _readable(name: str) -> str:
    if not name or name != name.upper() or not any(char.isalpha() for char in name):
        return name
    titled = re.sub(r"\b(Inc|Corp|Ltd|Co)\b(?![./])", r"\1.", name.title())
    if "/" in titled:
        head, tail = titled.rsplit("/", 1)
        if len(tail) == 2:
            titled = f"{head}/{tail.upper()}"
    return titled


def _names(settings: Settings, symbols: list[str]) -> dict[str, str]:
    import json

    path = settings.data_dir / "sec_company_tickers.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_ticker = {
        str(row.get("ticker", "")).upper(): str(row.get("title") or "").strip()
        for row in payload.values()
        if isinstance(row, dict)
    }
    return {symbol: _readable(by_ticker[symbol]) for symbol in symbols if by_ticker.get(symbol)}


@router.get("/{market}")
def get_portfolio(
    market: MarketCode,
    request: Request,
    risk_profile: Annotated[str, Query()] = "moderate",
    add: Annotated[list[str] | None, Query()] = None,
    remove: Annotated[list[str] | None, Query()] = None,
) -> dict[str, object]:
    if risk_profile not in RULES:
        risk_profile = "moderate"
    settings = cast(Settings, request.app.state.settings)
    service = cast(MarketDataService, request.app.state.market_service)
    profile = PROFILES[market]
    symbols = index_universe(market)
    extras = [symbol.upper() for symbol in (add or [])]
    directories = [settings.bulk_data_dir, settings.data_dir]
    provider = service.providers[market]
    closes = load_closes(symbols + extras + [profile.benchmark], directories, provider, settings.bulk_data_dir)
    benchmark = closes[profile.benchmark] if profile.benchmark in closes.columns else closes.iloc[:, 0]
    stock_closes = closes.drop(columns=[profile.benchmark], errors="ignore")
    counts = fund_counts(peek_book(settings.data_dir)) if market == MarketCode.US else None
    names = _names(settings, list(stock_closes.columns)) if market == MarketCode.US else {}
    return build_portfolio(
        stock_closes,
        benchmark,
        _sectors(market),
        names,
        counts,
        profile,
        risk_profile,
        extras,
        remove or [],
    )
