"""LLM access for the agents: structured output, one retry, then a deterministic fallback.

Every caller must handle ``None`` (LLM disabled, unreachable, or produced invalid output twice):
the pipeline always completes on deterministic templates.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, TypeVar

import httpx
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import Settings

log = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

SYSTEM_TEMPLATE = """You are the {role} in an investment research team.
You explain results produced by quantitative tools.
- Use ONLY the numbers in the TOOL RESULTS block, copied exactly as written.
- Never compute, convert or invent numbers.
- Ratios like 0.23 are decimals; do not rewrite them as percentages.
- If data is missing or there are warnings, say so.
- This is research, not personalized financial advice.
{instructions}
Respond in the JSON schema provided."""


def coerce_list(value: Any) -> Any:
    """Small models sometimes send a list as one string ("[a, b]" or bullet lines): split it."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except ValueError:
        pass
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    lines = text.splitlines() if "\n" in text else re.split(r",\s*(?=[*\-\w])", text)
    return [ln.strip().lstrip("*-\u2022 ").rstrip("*").strip() for ln in lines if ln.strip(" *-\u2022")]


class LLM:
    """Wraps a LangChain chat model. ``chat=None`` means disabled (template fallbacks only)."""

    def __init__(
        self, chat: BaseChatModel | None, name: str, timeout: float = 90.0, reason: str = ""
    ) -> None:
        self.chat = chat
        self.name = name if chat is not None else "none"
        self.timeout = timeout
        self.reason = reason  # why the LLM is disabled, if it is

    @property
    def enabled(self) -> bool:
        return self.chat is not None

    async def structured(
        self, schema: type[M], role: str, instructions: str, payload: dict[str, Any]
    ) -> tuple[M | None, str | None]:
        """(result, error). Retries once with the error appended; returns (None, error) after that."""
        if self.chat is None:
            return None, None
        runnable = self.chat.with_structured_output(schema, method="function_calling")
        messages: list[tuple[str, str]] = [
            ("system", SYSTEM_TEMPLATE.format(role=role, instructions=instructions)),
            ("human", "TOOL RESULTS:\n" + json.dumps(payload, default=str, separators=(",", ":"))),
        ]
        error = ""
        for attempt in (1, 2):
            try:
                out = await asyncio.wait_for(runnable.ainvoke(messages), self.timeout)
                if isinstance(out, schema):
                    return out, None
                if isinstance(out, dict):
                    return schema.model_validate(out), None
                error = f"unexpected output type {type(out).__name__}"
            except TimeoutError:
                return None, f"{role}: LLM timed out after {self.timeout:.0f}s"
            except Exception as exc:  # validation, parsing, transport
                error = f"{type(exc).__name__}: {exc}"
            log.info("llm %s attempt %d failed: %s", role, attempt, error[:200])
            messages.append(("human", f"Your previous answer was invalid ({error[:300]}). Answer again."))
        return None, f"{role}: LLM output invalid twice ({error[:200]})"


async def build_llm(settings: Settings) -> LLM:
    """Pick the configured provider. Ollama is probed first so a stopped server just disables text."""
    timeout = settings.llm_timeout_seconds
    if settings.llm_provider == "none":
        return LLM(None, "none", timeout, "LLM_PROVIDER=none")
    if settings.llm_provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            return LLM(
                None, "none", timeout, "langchain-anthropic is not installed (pip install -e .[anthropic])"
            )
        chat: BaseChatModel = ChatAnthropic(
            model=settings.anthropic_model, temperature=settings.llm_temperature, max_tokens=1024
        )
        return LLM(chat, settings.anthropic_model, timeout)

    model = await _pick_ollama_model(settings)
    if model is None:
        reason = (
            f"Ollama at {settings.ollama_base_url} is unreachable or has neither "
            f"{settings.llm_model} nor {settings.llm_fallback_model} pulled"
        )
        log.warning("LLM disabled: %s", reason)
        return LLM(None, "none", timeout, reason)
    from langchain_ollama import ChatOllama

    chat = ChatOllama(
        model=model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        num_ctx=settings.llm_num_ctx,
    )
    return LLM(chat, f"ollama/{model}", timeout)


async def _pick_ollama_model(settings: Settings) -> str | None:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{settings.ollama_base_url}/api/tags")
            r.raise_for_status()
            available = {m["name"] for m in r.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError):
        return None
    for wanted in (settings.llm_model, settings.llm_fallback_model):
        if wanted in available or f"{wanted}:latest" in available:
            return wanted
    return None
