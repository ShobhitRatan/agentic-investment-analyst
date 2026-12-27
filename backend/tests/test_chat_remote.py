"""The chat analyzes new companies, and a model on another computer can write for it."""

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agents.llm import LLM
from app.agents.store import RunStore
from app.chat import remote, worker
from app.chat.remote import ChatQueue, RemoteLLM
from app.chat.service import ChatService, Written, _wants_analysis
from app.main import create_app
from app.schemas.chat import ChatRequest
from app.screen.store import ScreenStore

from .agent_helpers import ScriptedLLM, make_market_service, make_settings
from .test_chat import ask
from .test_screen import example


async def no_facts(body: dict[str, Any]) -> list[dict[str, Any]]:
    return []


class ToolChat:
    """Asks for one lookup, then is ready."""

    def __init__(self) -> None:
        self.seen: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "ToolChat":
        assert [t.__name__ for t in tools] == ["look_up"]
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.seen = messages
        if len(messages) > 2:
            return AIMessage("ready")
        call = {"name": "look_up", "args": {"question": "Tell me about GM"}, "id": "1"}
        return AIMessage("", tool_calls=[call])


def test_the_model_looks_more_up_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "POLL_SECONDS", 0.01)
    fact = {"title": "Price of GM", "source": "prices", "lines": ["Last close $81.50"], "note": ""}
    asked: list[dict[str, Any]] = []

    async def fetch(body: dict[str, Any]) -> list[dict[str, Any]]:
        asked.append(body)
        return [fact]

    model = ScriptedLLM({"Written": [{"answer": "GM last closed at $81.50."}]})
    model.chat = ToolChat()  # type: ignore[assignment]
    queue = ChatQueue(tmp_path / "q.sqlite")
    queue.heartbeat("w", "qwen")
    llm = RemoteLLM(queue, "qwen")
    service = object.__new__(ChatService)

    async def exchange() -> str | None:
        async def serve() -> None:
            while not await worker.answer_one(queue, model, fetch):
                await asyncio.sleep(0.01)

        out, _ = await asyncio.gather(
            service._write(ChatRequest(question="And its rival?"), [], llm), serve()
        )
        return out

    assert asyncio.run(exchange()) == "GM last closed at $81.50."  # the looked-up figure passes the check
    assert asked == [{"question": "Tell me about GM", "market": "US", "risk_profile": "moderate"}]
    assert [f.title for f in llm.looked_up] == ["Price of GM"]
    model.script["Written"] = [{"answer": "GM last closed at $99.75."}]
    assert asyncio.run(exchange()) is None  # an invented one does not
    queue.close()


def test_the_facts_endpoint(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    with TestClient(create_app(settings, make_market_service(settings), LLM(None, "none"))) as client:
        r = client.post("/api/chat/facts", json={"question": "Price of Apple"})
        assert any(f["title"].startswith("Price of Apple") and f["lines"] for f in r.json())
        assert client.post("/api/chat/facts", json={"question": "Tell me a joke"}).json() == []


def test_a_general_question_analyzes_the_stock_and_saves_it(tmp_path: Path) -> None:
    reply = ask(tmp_path, LLM(None, "none"), "Which funds hold Apple?")
    store = RunStore(make_settings(tmp_path).data_dir / "analysis.sqlite")
    assert store.latest_reports(["AAPL"]) == {}  # not needed for this answer
    reply = ask(tmp_path, LLM(None, "none"), "Tell me about Apple")
    assert "Latest analysis of Apple" in reply["answer"]
    first = store.latest_reports(["AAPL"])["AAPL"][0]
    assert store.awaiting_summary("2000-01-01") == ["AAPL"]
    ask(tmp_path, LLM(None, "none"), "Tell me about Apple")
    assert store.latest_reports(["AAPL"])["AAPL"][0] == first  # reused, not run again
    store.save_report("r2", "AAPL", "2999-01-01", {"narrative_source": "llm"})
    assert store.awaiting_summary("2000-01-01") == []
    store.close()


def test_which_questions_need_an_analysis() -> None:
    assert _wants_analysis("Tell me about Ford") and _wants_analysis("What is the signal for Ford?")
    assert not _wants_analysis("Any news on Ford?") and not _wants_analysis("What is the price of Ford?")


def test_the_worker_answers_through_the_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "POLL_SECONDS", 0.01)
    queue = ChatQueue(tmp_path / "q.sqlite")
    assert queue.online_model() is None
    queue.heartbeat("w", "qwen")
    queue.heartbeat("w", "qwen")
    assert queue.online_model() == "qwen"

    async def exchange(model: LLM) -> tuple[Any, str | None]:
        async def serve() -> None:
            while not await worker.answer_one(queue, model, no_facts):
                await asyncio.sleep(0.01)

        out, _ = await asyncio.gather(
            RemoteLLM(queue, "qwen").structured(Written, "assistant", "Answer.", {"question": "Why?"}),
            serve(),
        )
        return out

    model = ScriptedLLM({"Written": [{"answer": "Because."}]})
    assert asyncio.run(exchange(model)) == (Written(answer="Because."), None)
    assert model.calls == [("Written", "Answer.", {"question": "Why?"})]
    out, error = asyncio.run(exchange(ScriptedLLM({})))
    assert out is None and error
    assert queue.query("SELECT * FROM chat_jobs") == []  # nothing is kept

    queue.execute("UPDATE chat_workers SET seen_at = '2000'")
    gone = asyncio.run(RemoteLLM(queue, "qwen").structured(Written, "a", "b", {}))
    assert gone == (None, "the computer with the model went offline")
    queue.heartbeat("w", "qwen")
    late = RemoteLLM(queue, "qwen")
    late.timeout = 0.05
    assert asyncio.run(late.structured(Written, "a", "b", {}))[1] == "no answer within 0s"
    assert queue.query("SELECT * FROM chat_jobs") == []
    queue.close()


def test_each_waiting_stock_is_written_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[tuple[list[str], list[str]]] = []

    async def publish(settings: Any) -> int:
        written.append((settings.publish_tickers_us, settings.publish_tickers_in))
        return 0

    monkeypatch.setattr(worker, "publish_only", publish)
    runs = RunStore(tmp_path / "r.sqlite")
    for symbol, at in (("F", "2999-01-01"), ("TCS.NS", "2999-01-02")):
        runs.save_report("r", symbol, at, {"narrative_source": "template"})
    tried: set[str] = set()
    settings = make_settings(tmp_path)
    assert [asyncio.run(worker.write_report(settings, runs, tried)) for _ in range(3)] == [
        "F",
        "TCS.NS",
        None,
    ]
    assert written == [(["F"], []), ([], ["TCS.NS"])]
    runs.close()


async def test_stocks_without_a_screen_get_one_once(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    runs, store = RunStore(tmp_path / "r.sqlite"), ScreenStore(settings)
    now = datetime.now(UTC)
    runs.save_report("r", "F", now.isoformat(), {})
    runs.save_report("r", "OLD", "2020-01-01", {})
    store.save(example("AAPL", screened_at=now))
    store.save(example("MSFT", screened_at=datetime(2020, 1, 1, tzinfo=UTC)))
    seen: list[str] = []

    class Fake:
        async def screen(self, symbol: str) -> Any:
            seen.append(symbol)
            if symbol == "TCS.NS":
                raise ValueError("no figures")
            return example(symbol, screened_at=now)

    fake: Any = Fake()
    tried: set[str] = set()
    portfolio = ["AAPL", "TCS.NS", "MSFT", "F"]
    end = time.monotonic() + 60
    assert await worker.write_screens(fake, runs, store, portfolio, tried, time.monotonic() - 1) == 0
    assert await worker.write_screens(fake, runs, store, portfolio, tried, end) == 2
    assert await worker.write_screens(fake, runs, store, portfolio, tried, end) == 0
    assert seen == ["F", "TCS.NS", "MSFT"]  # asked about first; the fresh one is left alone
    assert set(store.latest(portfolio)) == {"AAPL", "MSFT", "F"}
    runs.close()
    store.close()


async def test_a_question_stops_a_screen_which_then_starts_again() -> None:
    turns, events = worker.Turns(), list[str]()

    async def call() -> str:
        events.append("start")
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            events.append("stopped")
            raise
        return "screened"

    screen = asyncio.create_task(turns.between(call))
    await asyncio.sleep(0.01)
    with turns.question():
        await asyncio.sleep(0.02)
        events.append("answered")
    assert await screen == "screened"
    assert events == ["start", "stopped", "answered", "start"]


async def test_a_computer_that_cannot_screen_still_answers(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings = settings.model_copy(update={"llm_provider": "none"})
    assert worker.open_screener(settings, LLM(None, "none"), worker.Turns()) is None
