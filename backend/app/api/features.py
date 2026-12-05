"""Indicator and volatility endpoints (inputs for the D3 charts and, later, the agents)."""

from __future__ import annotations

import math
from typing import Annotated, Any, cast

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Query, Request

from app.api.errors import http_errors
from app.data.markets import MarketCode
from app.features.service import SHORT_HISTORY_SESSIONS, FeatureResult, FeatureService
from app.schemas.features import (
    ConePoint,
    IndicatorsResponse,
    Regime,
    VolatilityResponse,
    VolatilitySnapshot,
)
from app.schemas.market import Period

router = APIRouter(prefix="/api/market", tags=["features"])

# Raw/bookkeeping columns that are not indicators.
NON_FEATURE_COLUMNS = {"open", "high", "low", "volume", "filled", "suspect", "vol_regime"}
VOL_SERIES = ["hv_20", "hv_60", "parkinson_20", "garman_klass_20", "ewma_vol"]

MarketQuery = Annotated[
    MarketCode | None,
    Query(description="Force a market for bare symbols, e.g. TCS + IN -> TCS.NS"),
]


def get_feature_service(request: Request) -> FeatureService:
    return cast(FeatureService, request.app.state.feature_service)


ServiceDep = Annotated[FeatureService, Depends(get_feature_service)]


def _clean(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _columns(frame: pd.DataFrame, columns: list[str]) -> dict[str, list[float | None]]:
    return {c: [_clean(v) for v in frame[c].tolist()] for c in columns if c in frame}


def _base(result: FeatureResult, period: Period) -> dict[str, Any]:
    t, profile = result.ticker, result.ticker.profile
    return {
        "ticker": t.base,
        "symbol": t.symbol,
        "market": t.market,
        "currency": profile.currency,
        "currency_symbol": profile.currency_symbol,
        "period": period,
        "source": result.source,
        "fetched_at": result.fetched_at,
        "warnings": result.warnings,
        "quality": result.quality,
    }


@router.get("/{ticker}/indicators", response_model=IndicatorsResponse)
async def get_indicators(
    ticker: str, service: ServiceDep, period: Period = "1y", market: MarketQuery = None
) -> IndicatorsResponse:
    with http_errors():
        result = await service.get_features(ticker, period, market)
    frame = result.frame
    columns = [c for c in frame.columns if c not in NON_FEATURE_COLUMNS]
    return IndicatorsResponse(
        **_base(result, period),
        dates=[ts.date() for ts in frame.index],
        series=_columns(frame, columns),
    )


@router.get("/{ticker}/volatility", response_model=VolatilityResponse)
async def get_volatility(
    ticker: str, service: ServiceDep, period: Period = "1y", market: MarketQuery = None
) -> VolatilityResponse:
    with http_errors():
        result = await service.get_features(ticker, period, market)
    frame = result.frame
    last = frame.iloc[-1]

    def latest(col: str) -> float | None:
        return _clean(last[col]) if col in frame else None

    regimes = [cast(Regime, r) if isinstance(r, str) else None for r in frame["vol_regime"]]
    hv_since = None
    if latest("hv_20") is None:  # 20-day window longer than the history (recent listing)
        rets = np.log(frame["close"]).diff().dropna()
        if len(rets) >= 4:
            hv_since = _clean(rets.std() * np.sqrt(252))
    snapshot = VolatilitySnapshot(
        as_of=frame.index[-1].date(),
        hv_20=latest("hv_20"),
        hv_60=latest("hv_60"),
        parkinson_20=latest("parkinson_20"),
        garman_klass_20=latest("garman_klass_20"),
        ewma_vol=latest("ewma_vol"),
        downside_vol_60=latest("downside_vol_60"),
        atr_pct=latest("atr_pct"),
        hv_20_pct_1y=latest("hv_20_pct_1y"),
        hv_ratio_20_60=latest("hv_ratio_20_60"),
        regime=regimes[-1],
        volidx_level=latest("volidx_level"),
        volidx_pct_1y=latest("volidx_pct_1y"),
        history_sessions=result.sessions,
        short_history=result.sessions < SHORT_HISTORY_SESSIONS,
        hv_since_listing=hv_since,
    )
    return VolatilityResponse(
        **_base(result, period),
        snapshot=snapshot,
        cone=[ConePoint(**vars(row)) for row in result.cone],
        dates=[ts.date() for ts in frame.index],
        series=_columns(frame, VOL_SERIES),
        regimes=regimes,
    )
