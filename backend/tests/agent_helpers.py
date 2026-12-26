"""Shared fakes for the agent tests: a provider with fundamentals/news and a scripted LLM."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.agents.llm import LLM
from app.agents.nodes import AgentDeps
from app.config import Settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.features.service import FeatureService
from app.models.predict import Forecaster
from app.models.registry import ModelRegistry
from app.schemas.fundamentals import Fundamentals, NewsItem

from .conftest import FixtureProvider

HEADLINES = ["AAPL beats estimates", "Regulator opens AAPL probe", "AAPL launches a new product"]


class RichFixtureProvider(FixtureProvider):
    """Recorded prices plus canned fundamentals and news."""

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        return Fundamentals(
            symbol=symbol,
            name=f"{symbol} Corp",
            quote_type="EQUITY",
            profit_margin=0.2,
            return_on_equity=0.25,
            debt_to_equity=0.6,
            revenue_growth=0.08,
            earnings_growth=0.12,
            trailing_pe=28.0,
            free_cash_flow=1e9,
            next_earnings_date=date.today() + timedelta(days=60),
            source="fixture",
        )

    def get_news(self, symbol: str, limit: int) -> list[NewsItem]:
        now = datetime(2026, 12, 4, 12)
        return [NewsItem(title=t, publisher="Wire", published_at=now) for t in HEADLINES][:limit]


class ScriptedLLM(LLM):
    """Returns canned answers per output schema name; records every call."""

    def __init__(self, script: dict[str, list[Any]]) -> None:
        super().__init__(cast(BaseChatModel, object()), "scripted")
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def structured(  # type: ignore[override]
        self, schema: type[BaseModel], role: str, instructions: str, payload: dict[str, Any]
    ) -> tuple[BaseModel | None, str | None]:
        self.calls.append((schema.__name__, instructions, payload))
        queue = self.script.get(schema.__name__, [])
        answer = queue.pop(0) if len(queue) > 1 else (queue[0] if queue else None)
        if answer is None:
            return None, f"{role}: LLM output invalid twice (scripted failure)"
        return schema.model_validate(answer), None


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "model_dir": tmp_path / "models",
        "model_reports_dir": tmp_path / "reports",
        "llm_provider": "none",
        "agent_checkpointer": "memory",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def make_market_service(settings: Settings, rich: bool = True) -> MarketDataService:
    provider = RichFixtureProvider() if rich else FixtureProvider()
    return MarketDataService(settings, providers={MarketCode.US: provider, MarketCode.IN: provider})


def make_deps(tmp_path: Path, llm: LLM | None = None, rich: bool = True, **overrides: Any) -> AgentDeps:
    settings = make_settings(tmp_path, **overrides)
    market = make_market_service(settings, rich)
    features = FeatureService(market)
    forecaster = Forecaster(features, ModelRegistry(settings.model_dir, settings.model_reports_dir), settings)
    return AgentDeps(settings, market, features, forecaster, llm or LLM(None, "none"))
