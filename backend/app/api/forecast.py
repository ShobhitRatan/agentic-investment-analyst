"""Forecast endpoint: signal probabilities, growth range, volatility forecast, regime."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Query, Request

from app.api.errors import http_errors
from app.data.markets import MarketCode
from app.models.predict import Forecaster
from app.schemas.forecast import (
    ForecastResponse,
    GrowthBandOut,
    RegimeOut,
    SignalOut,
    VolForecastOut,
    VolOutlookOut,
)

router = APIRouter(prefix="/api/market", tags=["forecast"])


def get_forecaster(request: Request) -> Forecaster:
    return cast(Forecaster, request.app.state.forecaster)


ForecasterDep = Annotated[Forecaster, Depends(get_forecaster)]
MarketQuery = Annotated[
    MarketCode | None,
    Query(description="Force a market for bare symbols, e.g. TCS + IN -> TCS.NS"),
]


@router.get("/{ticker}/forecast", response_model=ForecastResponse)
async def get_forecast(
    ticker: str, forecaster: ForecasterDep, market: MarketQuery = None
) -> ForecastResponse:
    with http_errors():
        f = await forecaster.forecast(ticker, market)
    profile = f.ticker.profile
    vol = None
    if f.garch is not None:
        vol = VolForecastOut(
            model=f"{f.garch.kind}(1,1)-t",
            term_structure_20d=f.garch.term_structure[:20],
            avg_vol={str(h): f.garch.average_vol(h) for h in (21, 63, 252)},
            persistence=f.garch.persistence,
            long_run_vol=f.garch.long_run_vol,
        )
    return ForecastResponse(
        ticker=f.ticker.base,
        symbol=f.ticker.symbol,
        market=f.ticker.market,
        currency=profile.currency,
        currency_symbol=profile.currency_symbol,
        as_of=f.as_of.date(),
        signal=SignalOut(**asdict(f.signal)) if f.signal else None,
        growth=[GrowthBandOut(**asdict(b)) for b in f.growth],
        growth_model_version=f.growth_model_version,
        volatility_forecast=vol,
        regime=RegimeOut(state=f.regime, probs=f.regime_probs) if f.regime and f.regime_probs else None,
        vol_outlook=VolOutlookOut(**asdict(f.vol_outlook)) if f.vol_outlook else None,
        warnings=f.warnings,
    )
