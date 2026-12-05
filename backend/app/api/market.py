"""Market data endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.data.markets import PROFILES, InvalidTickerError, MarketCode
from app.data.provider import DataNotFoundError, ProviderUnavailableError
from app.data.service import MarketDataService
from app.schemas.market import Bar, HistoryResponse, Interval, MarketProfileOut, Period

router = APIRouter(prefix="/api/market", tags=["market"])


def get_market_service(request: Request) -> MarketDataService:
    service: MarketDataService = request.app.state.market_service
    return service


ServiceDep = Annotated[MarketDataService, Depends(get_market_service)]


@router.get("/profiles", response_model=list[MarketProfileOut])
def list_markets() -> list[MarketProfileOut]:
    return [
        MarketProfileOut(
            code=p.code,
            name=p.name,
            currency=p.currency,
            currency_symbol=p.currency_symbol,
            timezone=p.timezone,
            benchmark=p.benchmark,
            alt_benchmark=p.alt_benchmark,
            volatility_index=p.volatility_index,
        )
        for p in PROFILES.values()
    ]


@router.get("/{ticker}/history", response_model=HistoryResponse)
async def get_history(
    ticker: str,
    service: ServiceDep,
    period: Period = "1y",
    interval: Interval = "1d",
    market: Annotated[
        MarketCode | None,
        Query(description="Force a market for bare symbols, e.g. TCS + IN -> TCS.NS"),
    ] = None,
) -> HistoryResponse:
    try:
        result = await service.get_history(
            ticker, period=period, interval=interval, market=market
        )
    except InvalidTickerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DataNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    frame = result.series.frame
    bars = [
        Bar(
            date=ts.date(),
            open=row.open,
            high=row.high,
            low=row.low,
            close=row.close,
            volume=row.volume,
            filled=bool(row.filled),
            suspect=bool(row.suspect),
        )
        for ts, row in zip(frame.index, frame.itertuples(index=False), strict=True)
    ]
    profile = result.ticker.profile
    return HistoryResponse(
        ticker=result.ticker.base,
        symbol=result.ticker.symbol,
        market=result.ticker.market,
        exchange=result.ticker.exchange,
        currency=profile.currency,
        currency_symbol=profile.currency_symbol,
        interval=interval,
        period=period,
        source=result.source,
        fetched_at=result.fetched_at,
        bars=bars,
        quality=result.series.report,
    )
