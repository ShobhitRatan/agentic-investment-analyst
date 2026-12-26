"""Full analyses with the local models, saved where the hosted app reads them.

The hosted app cannot run Ollama. This computer scores the watchlist's headlines with both models and
writes the reports; the hosted app shows them, and reuses the scores and the summary in its own runs.
"""

from __future__ import annotations

import logging

from app.agents.runs import AnalysisRunManager
from app.config import Settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.features.service import FeatureService
from app.models.predict import Forecaster
from app.models.registry import ModelRegistry
from app.paper.news import label_new_headlines, save_headlines
from app.paper.store import PaperStore
from app.schemas.analysis import AnalysisRequest

log = logging.getLogger(__name__)


def publish_symbols(settings: Settings) -> dict[MarketCode, list[str]]:
    return {MarketCode.US: settings.publish_tickers_us, MarketCode.IN: settings.publish_tickers_in}


async def label_published(store: PaperStore, settings: Settings) -> int:
    """Save and label the newest headlines of the published stocks, ahead of all other news."""
    service = MarketDataService(settings)
    chosen = publish_symbols(settings)
    for market, symbols in chosen.items():
        await save_headlines(store, service, market, symbols)
    return await label_new_headlines(store, settings, [s for symbols in chosen.values() for s in symbols])


async def publish_reports(settings: Settings) -> tuple[int, int]:
    """(reports written, stocks that failed) for the published stocks, one market at a time."""
    shared = settings.model_copy(
        update={
            "database_url": settings.paper_database_url or settings.database_url,
            "agent_checkpointer": "memory",
            "runs_in_request": False,
            "report_best_of_models": True,
            "agent_max_runs_stored": None,  # the server cleans up; this login may not delete
        }
    )
    market_data = MarketDataService(shared)
    features = FeatureService(market_data)
    registry = ModelRegistry(shared.model_dir, shared.model_reports_dir)
    manager = AnalysisRunManager(shared, market_data, features, Forecaster(features, registry, shared))
    written = failed = 0
    try:
        for market, symbols in publish_symbols(settings).items():
            if not symbols:
                continue
            run = await manager.start(AnalysisRequest(tickers=symbols, market=market))
            assert run.task is not None
            await run.task
            ai = sum(r.ai_summary is not None for r in run.reports.values())
            log.info("%s: %d reports, %d with a written summary", market.value, len(run.reports), ai)
            for symbol, error in run.errors.items():
                log.warning("%s: %s", symbol, error)
            written, failed = written + len(run.reports), failed + len(symbols) - len(run.reports)
    finally:
        await manager.aclose()
    return written, failed
