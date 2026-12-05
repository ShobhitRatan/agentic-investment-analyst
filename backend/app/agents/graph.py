"""LangGraph wiring.

DataAgent -> 5 analysts in parallel -> RiskManager -> DecisionAgent <-> Critic -> ReportAgent.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.nodes import ANALYSTS, AgentDeps, build_nodes
from app.agents.state import AgentState


def route_after_data(state: AgentState) -> list[str] | str:
    """Fan out to every analyst, or stop if the data could not be used."""
    return END if state.get("aborted") else list(ANALYSTS)


def route_after_critic(state: AgentState) -> str:
    return "revise" if state.get("critique") else "ok"


def build_graph(
    deps: AgentDeps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[Any]:
    nodes = build_nodes(deps)
    g = StateGraph(AgentState)
    for name, fn in nodes.items():
        g.add_node(name, fn)  # type: ignore[call-overload]
    g.add_edge(START, "data")
    g.add_conditional_edges("data", route_after_data, [*ANALYSTS, END])
    for analyst in ANALYSTS:
        g.add_edge(analyst, "risk")  # fan-in: risk runs once, after all analysts
    g.add_edge("risk", "decision")
    g.add_edge("decision", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"revise": "decision", "ok": "report"})
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer)
