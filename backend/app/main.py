"""FastAPI application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agents.llm import LLM, build_llm
from app.agents.runs import AnalysisRunManager
from app.api import (
    analysis,
    backtest,
    chat,
    features,
    forecast,
    fundamentals,
    funds,
    market,
    paper,
    portfolio,
)
from app.backtest.service import BacktestService
from app.chat.service import ChatService
from app.config import Settings, get_settings
from app.data.service import MarketDataService
from app.features.service import FeatureService
from app.models.predict import Forecaster
from app.models.registry import ModelRegistry


def create_app(
    settings: Settings | None = None,
    market_service: MarketDataService | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await app.state.analysis.aclose()

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.market_service = market_service or MarketDataService(settings)
    app.state.feature_service = FeatureService(app.state.market_service)
    registry = ModelRegistry(settings.model_dir, settings.model_reports_dir)
    app.state.forecaster = Forecaster(app.state.feature_service, registry, settings)
    app.state.backtest_service = BacktestService(app.state.feature_service, registry)
    app.state.analysis = AnalysisRunManager(
        settings, app.state.market_service, app.state.feature_service, app.state.forecaster, llm
    )
    app.state.chat = ChatService(
        settings,
        app.state.analysis.store,
        app.state.market_service,
        [llm] if llm else None,
        app.state.forecaster,
        app.state.analysis.analyze,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(market.router)
    app.include_router(features.router)
    app.include_router(forecast.router)
    app.include_router(backtest.router)
    app.include_router(fundamentals.router)
    app.include_router(analysis.router)
    app.include_router(paper.router)
    app.include_router(portfolio.router)
    app.include_router(funds.router)
    app.include_router(chat.router)

    @app.get("/api/health", tags=["meta"])
    async def health() -> dict[str, str | bool | None]:
        active = llm or await build_llm(settings)
        temporary = settings.data_dir.as_posix().startswith("/tmp/")
        storage = "database" if settings.database_url else "temporary" if temporary else "local"
        return {
            "status": "ok",
            "llm_provider": settings.llm_provider,
            "llm": active.name,
            "llm_enabled": active.enabled,
            "llm_note": active.reason or None,
            "storage": storage,
        }

    return app


app = create_app()
