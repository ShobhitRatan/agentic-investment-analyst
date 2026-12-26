"""Provider selection: local Ollama tags, and a hosted provider with no key."""

from __future__ import annotations

import pytest

from app.agents.llm import _model_pulled, _pick_ollama_model, _resolved_name, build_llm
from app.config import Settings


def test_bare_ollama_name_matches_the_pulled_tag() -> None:
    available = {"qwen4:35b-a3b", "bge-m3:latest"}
    assert _model_pulled(available, "qwen4")
    assert _resolved_name(available, "qwen4") == "qwen4:35b-a3b"
    assert not _model_pulled(available, "qwen2.5:3b-instruct")


@pytest.mark.asyncio
async def test_only_chat_model_is_used_when_configured_tags_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_models(_settings: Settings) -> set[str]:
        return {"bge-m3:latest", "qwen4:35b-a3b"}

    monkeypatch.setattr("app.agents.llm._ollama_models", fake_models)
    settings = Settings(
        _env_file=None, llm_model="qwen2.5:3b-instruct", llm_fallback_model="llama3.2:3b"
    )
    assert await _pick_ollama_model(settings) == "qwen4:35b-a3b"


@pytest.mark.asyncio
async def test_openai_without_a_key_stays_on_templates() -> None:
    settings = Settings(
        _env_file=None, llm_provider="openai", openai_api_key=None, openai_model="grok-4-fast"
    )
    llm = await build_llm(settings)
    assert not llm.enabled
    assert llm.name == "none"
    assert "OPENAI_API_KEY" in llm.reason or "langchain-openai" in llm.reason
