"""Agent analysis endpoints: start a run, stream its events (SSE), fetch the result."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from app.agents.runs import AnalysisRunManager, RunNotFoundError
from app.api.errors import http_errors
from app.data.markets import MarketCode
from app.schemas.analysis import AnalysisRequest, AnalysisRunOut, AnalysisStarted, LatestReportsOut

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


def get_manager(request: Request) -> AnalysisRunManager:
    return cast(AnalysisRunManager, request.app.state.analysis)


ManagerDep = Annotated[AnalysisRunManager, Depends(get_manager)]


@router.post("", status_code=202, response_model=AnalysisStarted)
async def start_analysis(req: AnalysisRequest, manager: ManagerDep) -> AnalysisStarted:
    limit = manager.settings.analysis_max_tickers
    if len(req.tickers) > limit:
        raise HTTPException(status_code=422, detail=f"At most {limit} tickers per run")
    with http_errors():
        run = await manager.start(req)
    return AnalysisStarted(
        run_id=run.run_id,
        status=run.status,
        tickers=run.symbols,
        stream_url=f"/api/analysis/{run.run_id}/stream",
        result_url=f"/api/analysis/{run.run_id}",
    )


@router.get("/latest", response_model=LatestReportsOut)
async def latest_reports(
    manager: ManagerDep,
    tickers: Annotated[list[str], Query(min_length=1, max_length=50)],
    market: MarketCode | None = None,
) -> LatestReportsOut:
    """Newest report per ticker across all runs (e.g. `?tickers=AAPL&tickers=MSFT`)."""
    with http_errors():
        return await manager.latest(tickers, market)


@router.get("/{run_id}", response_model=AnalysisRunOut)
async def get_analysis(run_id: str, manager: ManagerDep) -> AnalysisRunOut:
    try:
        return (await manager.get(run_id)).to_out()
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{run_id}/stream")
async def stream_analysis(
    run_id: str,
    request: Request,
    manager: ManagerDep,
    last_event_id: Annotated[str | None, Header()] = None,
) -> StreamingResponse:
    """Server-Sent Events. Reconnecting clients send Last-Event-ID and get only newer events."""
    try:
        await manager.get(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    after = int(last_event_id) if last_event_id and last_event_id.isdigit() else -1

    async def events() -> AsyncIterator[str]:
        async for event in manager.stream(run_id, after):
            if await request.is_disconnected():
                return
            if event is None:
                yield ": ping\n\n"
                continue
            data = json.dumps(event.model_dump(mode="json"), separators=(",", ":"))
            yield f"id: {event.seq}\nevent: {event.type}\ndata: {data}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
