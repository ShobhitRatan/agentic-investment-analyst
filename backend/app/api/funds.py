"""Fund holders of a stock."""

from __future__ import annotations

from typing import Annotated, cast

from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.api.errors import http_errors
from app.config import Settings
from app.data.markets import MarketCode, resolve_ticker
from app.funds.lookup import fund_holders
from app.funds.overview import fund_detail, overview
from app.funds.store import FundStore
from app.schemas.funds import FundDetail, FundHoldersOut, FundsOverview

router = APIRouter(prefix="/api/funds", tags=["funds"])


# The reports change once a quarter: let the browser and the hosting network keep the answer for a while.
CACHE = "public, max-age=600, s-maxage=3600"


@router.get("", response_model=FundsOverview)
def get_overview(request: Request, response: Response) -> FundsOverview:
    """The followed funds, the stocks most of them hold, and what they bought and sold last quarter."""
    store = FundStore(cast(Settings, request.app.state.settings))
    try:
        found = overview(store)
    finally:
        store.close()
    response.headers["Cache-Control"] = CACHE
    return FundsOverview.model_validate(found)


@router.get("/fund/{fund_id}", response_model=FundDetail)
def get_fund(fund_id: str, request: Request, response: Response) -> FundDetail:
    """One fund's largest positions and its reported value by quarter."""
    store = FundStore(cast(Settings, request.app.state.settings))
    try:
        found = fund_detail(store, fund_id)
    finally:
        store.close()
    if found is None:
        raise HTTPException(404, "This fund is not followed here.")
    response.headers["Cache-Control"] = CACHE
    return FundDetail.model_validate(found)


@router.get("/{ticker}", response_model=FundHoldersOut)
def get_fund_holders(
    ticker: str,
    request: Request,
    market: Annotated[MarketCode | None, Query(description="Force a market for bare symbols")] = None,
) -> FundHoldersOut:
    with http_errors():
        resolved = resolve_ticker(ticker, market)
    return fund_holders(cast(Settings, request.app.state.settings), resolved.symbol)
