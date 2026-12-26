"""Fundamentals and news endpoints."""

from __future__ import annotations

import asyncio
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from app.api.errors import http_errors
from app.api.portfolio import load_screens
from app.data.company import build_profile
from app.data.markets import MarketCode, resolve_ticker
from app.data.service import MarketDataService
from app.schemas.company import CompanyProfile
from app.schemas.fundamentals import Fundamentals, NewsItem, SearchResult
from app.schemas.screen import Screen

router = APIRouter(prefix="/api/market", tags=["fundamentals"])

MarketQuery = Annotated[MarketCode | None, Query(description="Force a market for bare symbols")]


def get_market_service(request: Request) -> MarketDataService:
    return cast(MarketDataService, request.app.state.market_service)


ServiceDep = Annotated[MarketDataService, Depends(get_market_service)]


class NewsResponse(BaseModel):
    symbol: str
    items: list[NewsItem]


@router.get("/search", response_model=list[SearchResult])
async def search(
    service: ServiceDep,
    q: Annotated[str, Query(min_length=1, max_length=80, description="Company name or symbol")],
    market: MarketQuery = None,
    limit: Annotated[int, Query(ge=1, le=20)] = 8,
) -> list[SearchResult]:
    """Find a ticker from a company name: `?q=anthropic` -> ANT, `?q=tata consult&market=IN` -> TCS.NS."""
    with http_errors():
        results = await service.search(q, market, limit)
    if results is None:
        raise HTTPException(status_code=501, detail="The data provider has no search")
    return results


@router.get("/{ticker}/fundamentals", response_model=Fundamentals)
async def get_fundamentals(ticker: str, service: ServiceDep, market: MarketQuery = None) -> Fundamentals:
    with http_errors():
        result = await service.get_fundamentals(ticker, market)
    if result is None:
        raise HTTPException(status_code=501, detail="The data provider for this market has no fundamentals")
    return result


@router.get("/{ticker}/profile", response_model=CompanyProfile)
async def get_profile(ticker: str, service: ServiceDep, market: MarketQuery = None) -> CompanyProfile:
    """What the company does, where, for whom, and since when. Parts without a source are null."""
    with http_errors():
        return await build_profile(ticker, service, market)


@router.get("/{ticker}/screen", response_model=Screen | None)
async def get_screen(ticker: str, request: Request, market: MarketQuery = None) -> Screen | None:
    """The latest business quality screen; null if this company has not been screened."""
    with http_errors():
        symbol = resolve_ticker(ticker, market).symbol
    return (await asyncio.to_thread(load_screens, request.app.state.settings, [symbol])).get(symbol)


@router.get("/{ticker}/news", response_model=NewsResponse)
async def get_news(ticker: str, service: ServiceDep, market: MarketQuery = None) -> NewsResponse:
    with http_errors():
        items = await service.get_news(ticker, market)
    if items is None:
        raise HTTPException(status_code=501, detail="The data provider for this market has no news")
    return NewsResponse(symbol=resolve_ticker(ticker, market).symbol, items=items)
