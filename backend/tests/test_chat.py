import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents.llm import LLM
from app.agents.store import RunStore
from app.chat.facts import Fact, Lookup
from app.chat.service import ChatService, build_chat_llms
from app.chat.subject import find_subject
from app.data.markets import MarketCode
from app.funds.store import FundStore
from app.main import create_app
from app.paper.store import open_store
from app.schemas.chat import ChatMessage, ChatRequest
from app.schemas.fundamentals import SearchResult

from .agent_helpers import ScriptedLLM, make_market_service, make_settings
from .test_funds import COATUE, VIKING, holding

US, IN = MarketCode.US, MarketCode.IN


@pytest.mark.parametrize(
    ("question", "market", "stocks"),
    [
        ("Which other funds had Micron in their portfolio?", US, ["MU"]),
        ("which funds hold micron?", US, ["MU"]),
        ("Who owns AAPL and Nvidia", US, ["AAPL", "NVDA"]),
        ("Why is Target in the portfolio?", US, ["TGT"]),
        ("what is a good target price", US, []),
        ("Tell me about Reliance Industries", IN, ["RELIANCE.NS"]),
        ("is TCS a buy", IN, ["TCS.NS"]),
        ("What are Viking's largest positions?", US, []),
        ("Who is the CEO", US, []),
        ("Is Moody's in LT Foods or J.B. Hunt", IN, ["MCO", "LTFOODS.NS", "JBHT"]),
        ("Should I buy Tata Motors?", IN, ["TMCV.NS"]),
        ("Does Google beat Amazon", US, ["GOOGL", "AMZN"]),
        ("tell me about zomato", IN, ["ETERNAL.NS"]),
    ],
)
def test_companies_in_a_question(question: str, market: MarketCode, stocks: list[str]) -> None:
    assert sorted(find_subject(question, market).stocks) == sorted(stocks)


def test_funds_and_topics_in_a_question() -> None:
    assert find_subject("What are Viking's largest positions?", US).funds == [VIKING]
    assert find_subject("What does T. Rowe Price own?", US).funds == ["0000080255"]
    assert "backtest" in find_subject("Does it beat the market?", US).topics
    assert "popular" in find_subject("Which stocks are most held by funds?", US).topics
    assert not find_subject("Tell me a joke", US)


def ask(tmp_path: Path, llm: LLM, question: str, **body: Any) -> dict[str, Any]:
    settings = make_settings(tmp_path)
    store = FundStore(settings)
    if not store.quarters():
        store.save_filing(VIKING, "2026-09-30", "b", "2026-11-14", [holding("A1", 100, 12)])
        store.save_filing(COATUE, "2026-06-30", "c", "2026-08-14", [holding("A1", 50, 10)])
        store.save_filing(COATUE, "2026-09-30", "d", "2026-11-14", [holding("B1", 50, 10)])
        store.save_tickers([("A1", "AAPL", "APPLE INC"), ("B1", "V", "VISA INC")])
        news = open_store(settings)
        news.write(
            "INSERT INTO headlines (symbol, title, market, first_seen, score) VALUES (?, ?, ?, ?, ?)",
            [("RELIANCE.NS", "Profit rises", "IN", "now", 1.0)],
        )
        news.close()
    store.close()
    with TestClient(create_app(settings, make_market_service(settings), llm)) as client:
        r = client.post("/api/chat", json={"question": question, **body})
        assert r.status_code == 200, r.text
        reply: dict[str, Any] = r.json()
        return reply


def test_without_a_model_the_facts_are_shown(tmp_path: Path) -> None:
    reply = ask(tmp_path, LLM(None, "none"), "Which funds hold Apple?")
    assert reply["written_by"] == "data"
    assert (
        "Viking Global" in reply["answer"] and "Coatue Management (last held Jun 30, 2026)" in reply["answer"]
    )
    assert any("Sep 30, 2026" in s["source"] for s in reply["sources"])
    follow_up = ask(
        tmp_path,
        LLM(None, "none"),
        "Who sold it?",
        history=[{"role": "user", "text": "Which funds hold Apple?"}],
    )
    assert "Coatue" in follow_up["answer"]
    named = ask(
        tmp_path,
        LLM(None, "none"),
        "Did Coatue sell it?",
        history=[{"role": "user", "text": "Which funds hold Apple?"}],
    )
    assert "Coatue Management does not report holding it" in named["answer"]
    assert "Which funds hold Micron?" in ask(tmp_path, LLM(None, "none"), "Tell me a joke")["answer"]


def test_indian_stocks_answer_from_the_other_data(tmp_path: Path) -> None:
    funds = ask(tmp_path, LLM(None, "none"), "Which funds hold Reliance Industries?", market="IN")
    assert "do not file 13F reports" in funds["answer"]
    news = ask(tmp_path, LLM(None, "none"), "Any news on Reliance Industries?", market="IN")
    assert "Profit rises (positive" in news["answer"]


def test_a_model_words_the_answer_from_the_facts(tmp_path: Path) -> None:
    good = "One of the 2 followed funds, Viking Global, reports holding Apple as of Sep 30, 2026."
    llm = ScriptedLLM({"Written": [{"answer": good}]})
    reply = ask(tmp_path, llm, "Which funds hold Apple?")
    assert reply["written_by"] == "model" and reply["answer"] == good
    assert "Viking Global" in str(llm.calls[0][2]["FACTS"])


@pytest.mark.parametrize(
    "bad", ["Viking owns 987 million of it.", "Baupost Group holds it too.", "You should buy now."]
)
def test_invented_answers_are_replaced_by_the_facts(tmp_path: Path, bad: str) -> None:
    reply = ask(tmp_path, ScriptedLLM({"Written": [{"answer": bad}]}), "Which funds hold Apple?")
    assert reply["written_by"] == "data" and bad not in reply["answer"]


def test_a_rejected_answer_gets_a_second_try(tmp_path: Path) -> None:
    good = "Viking Global reports holding Apple as of Sep 30, 2026."
    llm = ScriptedLLM({"Written": [{"answer": "Apple will rise."}, {"answer": good}]})
    reply = ask(tmp_path, llm, "Which funds hold Apple?")
    assert reply["written_by"] == "model" and reply["answer"] == good
    assert "previous answer" not in llm.calls[0][1] and "will rise" in llm.calls[1][1]


def test_paid_answers_stop_at_the_daily_limit(tmp_path: Path) -> None:
    service = object.__new__(ChatService)
    service.settings = make_settings(tmp_path, chat_daily_limit=2)
    assert [service._under_limit(True) for _ in range(3)] == [True, True, False]


def test_a_fund_named_with_a_stock_gets_a_straight_answer(tmp_path: Path) -> None:
    answer = ask(tmp_path, LLM(None, "none"), "Does Coatue own Apple?")["answer"]
    assert "Coatue Management does not report holding it" in answer


class Yahoo:
    """Search results as Yahoo gives them, and no prices."""

    async def search(self, query: str, market: Any = None, limit: int = 8) -> list[SearchResult]:
        def hit(symbol: str, name: str, kind: str = "EQUITY") -> SearchResult:
            exchange = "BSE" if symbol.endswith(".BO") else "NASDAQ"
            home = "IN" if symbol.endswith(".BO") else "US"
            return SearchResult(symbol=symbol, name=name, exchange=exchange, market=home, quote_type=kind)

        return {
            "anthropic": [hit("ANTD", "Anthropic Bear ETF", "ETF"), hit("ANT", "Anthropic, PBC")],
            "rocket lab": [hit("RKLB", "Rocket Lab Corporation")],
            "citadel": [hit("CITADEL.BO", "Citadel Realty")],
        }.get(query.lower(), [hit("ZZ", "Something Else")])


def named(question: str, *earlier: str) -> tuple[list[str], list[str]]:
    service = object.__new__(ChatService)
    service.market_data = Yahoo()  # type: ignore[assignment]
    history = [ChatMessage(role="user", text=t) for t in earlier]
    subject = asyncio.run(service._subject(ChatRequest(question=question, history=history)))
    return subject.stocks, subject.unknown


def test_a_new_name_is_never_answered_with_the_earlier_stock() -> None:
    apple = "Tell me about Apple"
    assert named("Ok what is your forecast from Anthropic", apple) == (["ANT"], [])
    assert named("forecast for anthropic", apple) == (["ANT"], [])
    assert named("I asked for anthropic why did you give Apple", apple)[0] == ["ANT", "AAPL"]
    assert named("What about Blorptech", apple) == ([], ["Blorptech"])
    assert named("Did Citadel buy it?", apple) == (["AAPL"], ["Citadel"])
    assert named("how is rocket lab doing", apple) == (["RKLB"], [])
    assert named("how is micron doing", apple) == (["MU"], [])
    assert named("what is the P/E of Micron, buy/sell?", apple) == (["MU"], [])


def test_questions_without_a_name_go_on_about_the_earlier_stock() -> None:
    assert named("What is the forecast?", "Tell me about Apple") == (["AAPL"], [])
    assert named("Who sold it?", "forecast for anthropic") == (["ANT"], [])
    assert named("Thanks!", "Tell me about Apple") == ([], [])


def test_a_name_nobody_knows_is_said_to_be_unknown(tmp_path: Path) -> None:
    answer = ask(tmp_path, LLM(None, "none"), "What about Blorptech?")["answer"]
    assert 'could not find "Blorptech"' in answer


def test_a_forecast_question_gets_the_forecast(tmp_path: Path) -> None:
    answer = ask(tmp_path, LLM(None, "none"), "What is your forecast for Apple?")["answer"]
    assert answer.startswith("### Forecast for Apple") and "8 in 10 outcomes" in answer
    assert "Funds holding" not in answer


def test_a_general_question_gets_a_short_overview(tmp_path: Path) -> None:
    answer = ask(tmp_path, LLM(None, "none"), "Tell me about Apple")["answer"]
    assert (
        "1 of the 2 followed" in answer and "Viking Global:" not in answer and "Price to earnings" in answer
    )


def test_the_saved_model_text_is_used(tmp_path: Path) -> None:
    runs = RunStore(tmp_path / "runs.sqlite")
    sections = dict.fromkeys(("volatility", "fundamental", "technical", "sentiment", "risk"))
    base = {**sections, "action": "hold", "horizon": "3M", "confidence": 0.5, "as_of": "2026-12-24"}
    written = {**base, "narrative_source": "llm", "ai_summary": "Apple is steady.", "as_of": "2026-12-23"}
    newer = {**base, "narrative_source": "template", "ai_summary": None}
    for n, report in enumerate((written, newer)):
        runs.db.execute("INSERT INTO reports VALUES (?, ?, ?, ?)", str(n), "AAPL", str(n), json.dumps(report))
    lookup = Lookup(make_settings(tmp_path), runs, None, US, "moderate")  # type: ignore[arg-type]
    fact = lookup.report("AAPL")
    assert fact is not None and fact.short == ["Apple is steady. (written Dec 23, 2026)"]
    assert "Signal: hold for 3M, 50.0% confidence" in fact.lines


def test_the_better_of_two_answers_is_shown(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, chat_api_key="test")
    assert [m.name.split("/")[0] for m in asyncio.run(build_chat_llms(settings))] == ["qwen", "meta-llama"]
    facts = [
        Fact("Funds holding Apple", "13F reports for the quarter ending Sep 30, 2026", ["8 of 36 funds"])
    ]
    vague = "Some funds hold it, but it is hard to say more about them than that right now, sorry about this."
    good = "8 of 36 funds report holding Apple in the quarter ending Sep 30, 2026, about one in five of them."
    wrong = "987 of 36 funds report holding Apple in the quarter ending Sep 30, 2026, which is a lot of them."
    models = [ScriptedLLM({"Written": [{"answer": a}]}) for a in (vague, wrong, good)]
    service = object.__new__(ChatService)
    request = ChatRequest(question="Which funds hold Apple?")
    assert asyncio.run(service._best(request, facts, list(models))) == good
