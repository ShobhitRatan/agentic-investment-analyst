"""Lets a model on someone's own computer write for the hosted app, with the database in between.

The hosted app cannot reach that computer, so it saves each question with its facts and waits for the
answer. The worker (app/chat/worker.py) runs next to the model, picks the question up and saves the
answer. Rows are deleted as soon as they are answered or given up. Without a worker nothing waits.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ValidationError

from app.agents.llm import LLM
from app.chat.facts import Fact
from app.db import Database

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_jobs (
    id         TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload    TEXT NOT NULL,
    claimed_at TEXT,
    answer     TEXT
);
CREATE TABLE IF NOT EXISTS chat_workers (
    name    TEXT PRIMARY KEY,
    model   TEXT NOT NULL,
    seen_at TEXT NOT NULL
);
"""
WAIT_SECONDS = 240.0  # the hosting service ends a request after 300
POLL_SECONDS = 1.0
HEARTBEAT_SECONDS = 10.0
ONLINE_SECONDS = 35  # a worker not seen for longer counts as switched off


def _ago(seconds: float) -> str:
    return (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat()


class ChatQueue(Database):
    def __init__(self, target: Any) -> None:
        super().__init__(target, SCHEMA)

    # --- the hosted app -----------------------------------------------------------------------

    def online_model(self) -> str | None:
        rows = self.query(
            "SELECT model FROM chat_workers WHERE seen_at > ? ORDER BY seen_at DESC LIMIT 1",
            _ago(ONLINE_SECONDS),
        )
        return str(rows[0]["model"]) if rows else None

    def ask(self, payload: dict[str, Any]) -> str:
        self.execute("DELETE FROM chat_jobs WHERE created_at < ?", _ago(600))  # left by a stopped server
        job = uuid.uuid4().hex
        self.execute(
            "INSERT INTO chat_jobs (id, created_at, payload) VALUES (?, ?, ?)",
            job, _ago(0), json.dumps(payload, default=str),
        )  # fmt: skip
        return job

    def answer_to(self, job: str) -> dict[str, Any] | None:
        rows = self.query("SELECT answer FROM chat_jobs WHERE id = ? AND answer IS NOT NULL", job)
        return json.loads(rows[0]["answer"]) if rows else None

    def drop(self, job: str) -> None:
        self.execute("DELETE FROM chat_jobs WHERE id = ?", job)

    # --- the worker ---------------------------------------------------------------------------

    def heartbeat(self, name: str, model: str) -> None:
        self.execute(
            "INSERT INTO chat_workers VALUES (?, ?, ?) "
            "ON CONFLICT (name) DO UPDATE SET model = excluded.model, seen_at = excluded.seen_at",
            name, model, _ago(0),
        )  # fmt: skip

    def take(self) -> tuple[str, dict[str, Any]] | None:
        """The oldest waiting question; only one worker ever gets it."""
        rows = self.query(
            "SELECT id, payload FROM chat_jobs WHERE claimed_at IS NULL AND created_at > ? "
            "ORDER BY created_at LIMIT 1",
            _ago(WAIT_SECONDS),
        )
        if not rows:
            return None
        sql = "UPDATE chat_jobs SET claimed_at = ? WHERE id = ? AND claimed_at IS NULL"
        if self.execute(sql, _ago(0), rows[0]["id"]) != 1:
            return None
        return rows[0]["id"], json.loads(rows[0]["payload"])

    def save_answer(self, job: str, answer: dict[str, Any]) -> None:
        self.execute("UPDATE chat_jobs SET answer = ? WHERE id = ?", json.dumps(answer), job)


class RemoteLLM(LLM):
    """Looks like any other model to the chat, but its answers come through the queue."""

    def __init__(self, queue: ChatQueue, model: str) -> None:
        super().__init__(None, "none", WAIT_SECONDS)
        self.queue, self.name = queue, model
        self.looked_up: list[Fact] = []  # facts the model fetched itself for this question

    @property
    def enabled(self) -> bool:
        return True

    async def structured[T: BaseModel](
        self, schema: type[T], role: str, instructions: str, payload: dict[str, Any]
    ) -> tuple[T | None, str | None]:
        asked = {"role": role, "instructions": instructions, "payload": payload}
        job = await asyncio.to_thread(self.queue.ask, asked)
        try:
            async with asyncio.timeout(self.timeout):
                while (out := await asyncio.to_thread(self.queue.answer_to, job)) is None:
                    if await asyncio.to_thread(self.queue.online_model) is None:
                        return None, "the computer with the model went offline"
                    await asyncio.sleep(POLL_SECONDS)
            if out.get("error"):
                return None, str(out["error"])
            self.looked_up = [Fact(**f) for f in out.get("facts", [])]
            return schema.model_validate(out["result"]), None
        except TimeoutError:
            return None, f"no answer within {self.timeout:.0f}s"
        except (ValidationError, KeyError, TypeError) as e:
            return None, f"unusable answer: {type(e).__name__}"
        finally:
            await asyncio.to_thread(self.queue.drop, job)
