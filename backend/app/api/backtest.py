"""Backtest endpoints."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Annotated, cast

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.errors import http_errors
from app.backtest.service import BacktestService, BacktestUnavailableError
from app.backtest.strategies import STRATEGIES
from app.schemas.backtest import BacktestRequest, BacktestResponse, MetricsOut, StrategyOut, TradeOut

router = APIRouter(prefix="/api/backtest", tags=["backtest"])


def get_backtest_service(request: Request) -> BacktestService:
    return cast(BacktestService, request.app.state.backtest_service)


ServiceDep = Annotated[BacktestService, Depends(get_backtest_service)]


def _series(s: pd.Series, index: pd.Index) -> list[float | None]:
    out: list[float | None] = []
    for v in s.reindex(index).tolist():
        out.append(float(v) if v is not None and not pd.isna(v) and math.isfinite(float(v)) else None)
    return out


@router.get("/strategies", response_model=list[StrategyOut])
def list_strategies() -> list[StrategyOut]:
    return [
        StrategyOut(name=s.name, description=s.description, needs_model=s.fn is None)
        for s in STRATEGIES.values()
    ]


@router.post("", response_model=BacktestResponse)
async def run_backtest(req: BacktestRequest, service: ServiceDep) -> BacktestResponse:
    try:
        with http_errors():
            run = await service.run(
                req.ticker,
                req.strategy,
                req.period,
                req.market,
                req.cost_bps,
                req.execution_lag,
                req.model_version,
            )
    except BacktestUnavailableError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    s, h, b = run.strategy_result, run.buy_and_hold, run.benchmark
    idx = s.equity.index
    profile = run.ticker.profile
    equity = {"strategy": _series(s.equity, idx), "buy_and_hold": _series(h.equity, idx)}
    dd = {"strategy": _series(s.drawdown, idx), "buy_and_hold": _series(h.drawdown, idx)}
    if b is not None:
        equity["benchmark"] = _series(b.equity, idx)
        dd["benchmark"] = _series(b.drawdown, idx)
    return BacktestResponse(
        ticker=run.ticker.base,
        symbol=run.ticker.symbol,
        market=run.ticker.market,
        currency=profile.currency,
        currency_symbol=profile.currency_symbol,
        strategy=req.strategy,
        description=STRATEGIES[req.strategy].description,
        period=req.period,
        start=idx[0].date(),
        end=idx[-1].date(),
        cost_bps=run.cost_bps,
        execution_lag=run.lag,
        risk_free=run.risk_free,
        metrics=MetricsOut(**s.metrics.to_dict()),
        buy_and_hold=MetricsOut(**h.metrics.to_dict()),
        benchmark=MetricsOut(**b.metrics.to_dict()) if b is not None else None,
        benchmark_symbol=run.benchmark_symbol,
        dates=[ts.date() for ts in idx],
        equity=equity,
        drawdown=dd,
        position=[float(v) for v in s.position.tolist()],
        trades=[
            TradeOut(
                **{
                    **asdict(t),
                    "entry_date": t.entry_date.date(),
                    "exit_date": t.exit_date.date() if t.exit_date is not None else None,
                }
            )
            for t in s.trades
        ],
        warnings=run.warnings,
    )
