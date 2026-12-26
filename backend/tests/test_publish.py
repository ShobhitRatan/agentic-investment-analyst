"""Results made by the local models on one computer, used by a server that has no model."""

import asyncio
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents import runs
from app.agents.drafts import draft_issues, draft_score
from app.agents.llm import LLM
from app.agents.nodes import reusable_summary
from app.config import Settings
from app.data.service import MarketDataService
from app.main import create_app
from app.paper import news, publish
from app.paper.store import open_store

from .agent_helpers import HEADLINES, ScriptedLLM, make_market_service, make_settings

INTRO = "The composite signal rests mainly on fundamentals, and volatility is the main risk."
TODAY = date(2026, 12, 25)


def saved(**changes: Any) -> dict[str, Any]:
    return {"ai_summary": "The score is 0.31.", "action": "hold", "as_of": "2026-12-25"} | changes


def test_summary_is_reused_only_while_it_describes_the_signal() -> None:
    assert reusable_summary(saved(), "hold", TODAY, {0.31}) == "The score is 0.31."
    dated = "**Summary from Dec 25, 2026:** The score is 0.31."
    assert reusable_summary(saved(), "hold", TODAY, {0.52}) == dated
    older = reusable_summary(saved(as_of="2026-12-23"), "hold", TODAY, {0.31})
    assert older is not None and older.startswith("**Summary from Dec 23, 2026:**")
    assert reusable_summary(saved(), "buy", TODAY, {0.31}) is None
    assert reusable_summary(saved(as_of="2026-12-20"), "hold", TODAY, {0.31}) is None
    assert reusable_summary(saved(as_of="2026-12-26"), "hold", TODAY, {0.31}) is None
    assert reusable_summary(saved(ai_summary=None), "hold", TODAY, {0.31}) is None
    assert reusable_summary(None, "hold", TODAY, set()) is None


def test_the_better_draft_wins() -> None:
    drivers = ["fundamental", "technical", "sentiment"]
    good = "The composite signal is hold. Fundamentals lead, technicals are weak, and the risk is volatility."
    vague = "The stock looks interesting and many things are going on."
    assert draft_score(good, "hold", drivers) > draft_score(vague, "hold", drivers)
    assert draft_score(good, "hold", drivers) > draft_score(good.replace("hold", "buy"), "hold", drivers)
    assert draft_issues(good, set()) == []
    assert draft_issues("The price is likely to rise.", set()) and draft_issues("Up 987%.", {1.0})
    # with a volatility outlook, only volatility may be said to rise or fall
    assert draft_issues("Volatility is likely to rise.", set())
    assert draft_issues("Volatility is likely to rise.", set(), volatility_outlook=True) == []
    assert draft_issues("Volatility will rise and the price will fall.", set(), volatility_outlook=True)
    assert draft_issues("With high volatility, the price will rise.", set(), volatility_outlook=True)
    assert draft_issues("Volatility will rise, so investors should wait.", set(), volatility_outlook=True)


def analyze(settings: Settings, symbol: str) -> dict[str, Any]:
    app = create_app(settings, make_market_service(settings), LLM(None, "none"))
    with TestClient(app) as client:
        run = client.post("/api/analysis", json={"tickers": [symbol]}).json()
        client.get(run["stream_url"])
        report: dict[str, Any] = client.get(run["result_url"]).json()["reports"][symbol]
        return report


def test_a_server_without_a_model_shows_the_published_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def scripted(intro: str) -> ScriptedLLM:
        return ScriptedLLM(
            {
                "HeadlineLabels": [{"labels": ["positive", "negative", "positive"]}],
                "Narrative": [{"intro": intro}],
                "Rationale": [{"points": ["Fundamentals support the signal."]}],
            }
        )

    async def llm(settings: object) -> ScriptedLLM:
        return scripted("Up 987% and rising.")  # invented number: this draft must lose

    async def both(settings: object, main: LLM) -> list[LLM]:
        second = scripted(INTRO)
        second.name = "second"
        return [main, second]

    def market(settings: Settings) -> MarketDataService:
        return make_market_service(settings)

    for module in (runs, news):
        monkeypatch.setattr(module, "build_llm", llm)
        monkeypatch.setattr(module, "build_sentiment_llms", both)
    monkeypatch.setattr(publish, "MarketDataService", market)
    settings = make_settings(tmp_path, publish_tickers_us=["AAPL"], publish_tickers_in=[])

    before = analyze(settings, "AAPL")
    assert before["sentiment"]["method"] == "none" and before["ai_summary"] is None

    store = open_store(settings)
    assert asyncio.run(publish.label_published(store, settings)) == len(HEADLINES)
    store.close()
    assert asyncio.run(publish.publish_reports(settings)) == (1, 0)

    after = analyze(settings, "AAPL")
    assert after["llm"] == "none" and after["narrative_source"] == "template"
    assert after["sentiment"]["method"] == "llm" and after["sentiment"]["score"] != 0
    assert [h["label"] for h in after["sentiment"]["headlines"]] == ["positive", "positive", "negative"]
    assert after["ai_summary"] is not None and INTRO in after["narrative"]
    other = analyze(settings, "RELIANCE.NS")
    assert other["sentiment"]["method"] == "none" and other["ai_summary"] is None


def test_partly_scored_news_says_what_is_missing(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    store = open_store(settings)
    store.write(
        "INSERT INTO headlines (symbol, title, market, first_seen, score) VALUES (?, ?, ?, ?, ?)",
        [("AAPL", HEADLINES[0], "US", "now", 1.0), ("AAPL", HEADLINES[1], "US", "now", None)],
    )
    store.close()
    sentiment = analyze(settings, "AAPL")["sentiment"]
    assert sentiment["score"] > 0 and "Headlines not scored yet: 2." in sentiment["summary"]
    assert [h["label"] for h in sentiment["headlines"]][1:] == [None, None]
