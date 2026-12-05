"""Shared LangGraph state. Agent results are stored as JSON dicts of the models in
app/schemas/analysis.py so checkpoints stay serializable."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict, TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


class AgentState(TypedDict, total=False):
    # inputs
    ticker: str
    market: str | None
    horizon: str
    risk_profile: str
    # agent results (dicts of DataSummary, VolatilityResult, ...)
    data: dict[str, Any]
    volatility: dict[str, Any]
    technical: dict[str, Any]
    fundamental: dict[str, Any]
    sentiment: dict[str, Any]
    forecast: dict[str, Any]
    risk: dict[str, Any]
    decision: dict[str, Any]
    critique: list[str]
    revisions: int
    report: dict[str, Any]
    aborted: str | None
    # appended by nodes (reducers merge parallel writes)
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    critique_log: Annotated[list[str], operator.add]  # every Critic verdict, for the report


def read(state: AgentState, key: str, model: type[M]) -> M | None:
    """Typed view of one agent's result, or None if that agent did not produce one."""
    raw: Any = state.get(key)
    return model.model_validate(raw) if raw else None
