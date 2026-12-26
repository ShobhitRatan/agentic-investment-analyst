from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.graph import build_graph
from app.agents.nodes import ANALYSTS, AgentDeps
from app.schemas.analysis import AnalysisReport

from .agent_helpers import HEADLINES, ScriptedLLM, make_deps

NODES = ["data", *ANALYSTS, "risk", "decision", "critic", "report"]


async def run_graph(deps: AgentDeps, ticker: str = "AAPL") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    graph = build_graph(deps, InMemorySaver())
    config: Any = {"configurable": {"thread_id": f"test:{ticker}"}}
    inputs = {"ticker": ticker, "horizon": "3M", "risk_profile": "moderate", "revisions": 0}
    events = [dict(e) async for e in graph.astream(inputs, config, stream_mode="custom")]
    return (await graph.aget_state(config)).values, events


async def test_graph_without_llm_completes_with_typed_results(tmp_path: Path) -> None:
    state, events = await run_graph(make_deps(tmp_path))
    report = AnalysisReport.model_validate(state["report"])
    assert report.symbol == "AAPL" and report.action in {"buy", "hold", "sell"}
    assert report.narrative_source == "template" and report.decision.rationale_source == "template"
    assert report.llm == "none" and report.errors == []
    for section in ("volatility", "technical", "fundamental", "sentiment", "forecast"):
        assert getattr(report, section) is not None, section
    assert report.fundamental and report.fundamental.available
    assert report.sentiment and report.sentiment.method == "none"  # no LLM: headlines kept, not scored
    assert [h.title for h in report.sentiment.headlines] == HEADLINES
    assert report.forecast and not report.forecast.model_promoted
    assert 0 <= report.confidence <= 1 and "Not investment advice" in report.disclaimer

    started = [e["node"] for e in events if e["type"] == "node_started"]
    finished = [e["node"] for e in events if e["type"] == "node_finished"]
    assert sorted(started) == sorted(NODES) and sorted(finished) == sorted(NODES)
    # fan-out / fan-in: every analyst finishes before risk starts
    order = [(e["type"], e["node"]) for e in events]
    risk_start = order.index(("node_started", "risk"))
    assert all(order.index(("node_finished", a)) < risk_start for a in ANALYSTS)
    assert order.index(("node_finished", "data")) < min(order.index(("node_started", a)) for a in ANALYSTS)


async def test_llm_text_is_used_when_numbers_check_out(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        {
            "HeadlineLabels": [{"labels": ["positive", "negative", "positive"]}],
            "Rationale": [
                {"points": ["Technical trend supports it (technical.trend).", "Risk is moderate."]}
            ],
            "Narrative": [{"intro": "The trend is intact."}],
        }
    )
    state, _ = await run_graph(make_deps(tmp_path, llm))
    report = AnalysisReport.model_validate(state["report"])
    assert report.sentiment and report.sentiment.method == "llm"
    assert report.sentiment.score == pytest.approx(1 / 3, abs=1e-4)
    assert [h.label for h in report.sentiment.headlines] == ["positive", "negative", "positive"]
    assert report.decision.rationale_source == "llm" and report.decision.rationale[0].startswith("Technical")
    assert report.narrative_source == "llm" and report.narrative.startswith("The trend is intact.")
    assert report.headline.startswith("AAPL Corp: ")  # headline is always the template
    assert report.revisions == 0 and report.errors == [] and report.llm == "scripted"


async def test_critic_sends_invented_numbers_back_then_falls_back(tmp_path: Path) -> None:
    bad = {"points": ["The model gives P(buy) 0.987 (forecast.probs)."]}
    llm = ScriptedLLM({"Rationale": [bad], "Narrative": [{"intro": "Up 987%"}]})
    state, _ = await run_graph(make_deps(tmp_path, llm))
    report = AnalysisReport.model_validate(state["report"])
    rationale_calls = [c for c in llm.calls if c[0] == "Rationale"]
    assert len(rationale_calls) == 3  # first draft + 2 revisions
    assert "previous draft had these problems" in rationale_calls[1][1] and "0.987" in rationale_calls[1][1]
    assert report.revisions == 2 and report.decision.rationale_source == "template"
    assert len(report.critique) == 3 and all("0.987" in c for c in report.critique)
    assert any(e.startswith("critic:") for e in report.errors)
    assert report.narrative_source == "template" and any(e.startswith("report:") for e in report.errors)


async def test_critic_accepts_a_corrected_draft(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        {
            "Rationale": [
                {"points": ["The model puts P(buy) at 0.987."]},
                {"points": ["The technical trend supports the decision (technical.trend)."]},
            ]
        }
    )
    state, _ = await run_graph(make_deps(tmp_path, llm))
    report = AnalysisReport.model_validate(state["report"])
    assert report.revisions == 1 and report.decision.rationale_source == "llm"
    assert report.critique[-1].endswith("numbers verified")


async def test_a_rejected_summary_goes_back_once_with_its_problems(tmp_path: Path) -> None:
    llm = ScriptedLLM({"Narrative": [{"intro": "The price will rise."}, {"intro": "The trend is intact."}]})
    state, _ = await run_graph(make_deps(tmp_path, llm))
    report = AnalysisReport.model_validate(state["report"])
    calls = [c for c in llm.calls if c[0] == "Narrative"]
    assert len(calls) == 2 and "'will rise'" in calls[1][1]
    assert report.narrative_source == "llm" and report.ai_summary == "The trend is intact."
    assert not any(e.startswith("report:") for e in report.errors)


async def test_llm_failure_falls_back_to_templates(tmp_path: Path) -> None:
    state, _ = await run_graph(make_deps(tmp_path, ScriptedLLM({})))
    report = AnalysisReport.model_validate(state["report"])
    assert report.decision.rationale_source == "template" and report.narrative_source == "template"
    assert report.sentiment and report.sentiment.method == "none" and report.sentiment.score == 0
    assert any("scripted failure" in e for e in report.errors)


async def test_failing_analyst_is_recorded_and_the_run_completes(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)

    async def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("model store offline")

    deps.forecaster.forecast = broken  # type: ignore[method-assign]
    state, events = await run_graph(deps)
    report = AnalysisReport.model_validate(state["report"])
    assert report.forecast is None
    assert any("forecast: RuntimeError: model store offline" in e for e in report.errors)
    assert any("No validated signal model" in n for n in report.decision.notes)
    assert any(e["type"] == "node_finished" and e["node"] == "report" for e in events)


async def test_unusable_ticker_aborts_after_data(tmp_path: Path) -> None:
    state, events = await run_graph(make_deps(tmp_path), "ZZZZ")
    assert "No fixture for ZZZZ" in state["aborted"] and "report" not in state
    assert {e["node"] for e in events} == {"data"}


async def test_crisis_regime_veto_for_conservative_profile(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)
    graph = build_graph(deps, InMemorySaver())
    config: Any = {"configurable": {"thread_id": "veto"}}
    inputs = {"ticker": "AAPL", "horizon": "3M", "risk_profile": "conservative", "revisions": 0}
    await graph.ainvoke(inputs, config)
    # force a crisis regime and re-run the risk -> decision tail from the checkpoint
    state = (await graph.aget_state(config)).values
    vol = {**state["volatility"], "regime": "crisis"}
    await graph.aupdate_state(config, {"volatility": vol}, as_node="volatility")
    await graph.ainvoke(None, config)
    final = (await graph.aget_state(config)).values
    assert final["risk"]["allow_buy"] is False
    assert final["decision"]["action"] != "buy"
    assert "no new buys" in final["risk"]["vetoes"][0]


async def test_sentiment_survives_one_model_failing(tmp_path: Path) -> None:
    deps = make_deps(tmp_path, ScriptedLLM({}))
    good = ScriptedLLM({"HeadlineLabels": [{"labels": ["positive", "neutral", "positive"]}]})
    deps.sentiment_llms = [ScriptedLLM({}), good]
    state, _ = await run_graph(deps)
    report = AnalysisReport.model_validate(state["report"])
    assert report.sentiment and report.sentiment.method == "llm" and report.sentiment.score > 0
    assert any("sentiment analyst" in e for e in report.errors)
