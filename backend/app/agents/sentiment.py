"""Headline sentiment: labels from the LLM(s), score from fixed arithmetic.

Used by the SentimentAgent and by scripts/compare_llms.py, so the benchmark measures exactly
the prompt and parsing that users get.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model, field_validator

from app.agents.llm import LLM, coerce_list

Label = Literal["positive", "negative", "neutral"]
LABEL_VALUE: dict[str, float] = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
BATCH_SIZE = 10  # a 3B model loses count on longer lists

# "plain" is used; "guided" scored lower for both models (scripts/compare_llms.py, Dec 2026).
INSTRUCTIONS: dict[str, str] = {
    "plain": (
        "Classify each numbered headline's likely effect on {target} as positive, negative or "
        "neutral. Return exactly {n} labels in order. Use neutral when unsure."
    ),
    "guided": (
        "Classify each numbered headline's likely effect on {target}. Return exactly {n} labels in "
        "order.\n"
        "positive: earnings beat, raised guidance or price target, upgrade, contract win, approval, "
        "buyback or dividend increase, shares rising.\n"
        "negative: earnings miss, cut guidance or price target, downgrade, lawsuit, probe, recall, "
        "layoffs, offering that dilutes holders, shares falling.\n"
        "neutral: facts, schedules, opinion or general news with no clear effect."
    ),
}


class HeadlineLabels(BaseModel):
    labels: list[Label] = Field(description="One label per numbered headline, in the same order")

    @field_validator("labels", mode="before")
    @classmethod
    def _labels(cls, v: Any) -> Any:
        items = coerce_list(v)
        return [str(x).strip().lower() for x in items] if isinstance(items, list) else items


def _schema(n: int) -> type[HeadlineLabels]:
    """HeadlineLabels whose JSON schema asks for exactly `n` items (Ollama enforces it while writing)."""
    labels = Field(description=f"Exactly {n} labels", json_schema_extra={"minItems": n, "maxItems": n})
    return create_model("HeadlineLabels", __base__=HeadlineLabels, labels=(list[Label], labels))


async def label_headlines(
    llm: LLM, titles: Sequence[str], target: str, context: dict[str, Any], prompt: str = "plain"
) -> tuple[list[Label] | None, str | None]:
    """One label per title, or (None, error). Long lists are sent in batches."""
    labels: list[Label] = []
    for start in range(0, len(titles), BATCH_SIZE):
        batch = titles[start : start + BATCH_SIZE]
        out, error = await llm.structured(
            _schema(len(batch)),
            "sentiment analyst",
            INSTRUCTIONS[prompt].format(target=target, n=len(batch)),
            {**context, "headlines": [f"{i + 1}. {t}" for i, t in enumerate(batch)]},
        )
        if out is None or len(out.labels) != len(batch):
            got = len(out.labels) if out else 0
            return None, error or f"sentiment: expected {len(batch)} labels, got {got}"
        labels += out.labels
    return labels, None


HALF_LIFE_DAYS = 7.0
MIN_EVIDENCE = 3.0  # fewer (or older) headlines than this many fresh ones pull the score toward 0


def headline_weight(published: datetime | None, as_of: date) -> float:
    """1 for today's news, halving every HALF_LIFE_DAYS; undated headlines count as a week old."""
    age = HALF_LIFE_DAYS if published is None else max((as_of - published.date()).days, 0)
    return math.pow(0.5, age / HALF_LIFE_DAYS)


def average_labels(answers: Sequence[Sequence[Label]]) -> list[float]:
    """Mean label value per headline: agreement counts fully, a lone opinion half, opposites cancel."""
    return [sum(LABEL_VALUE[x] for x in labels) / len(labels) for labels in zip(*answers, strict=True)]


def to_label(value: float) -> Label:
    return "positive" if value > 0 else "negative" if value < 0 else "neutral"


def sentiment_score(values: Sequence[float], published: Sequence[datetime | None], as_of: date) -> float:
    """Recency-weighted average label value in -1..1. One old headline must not swing a decision."""
    weights = [headline_weight(p, as_of) for p in published]
    total = sum(w * v for w, v in zip(weights, values, strict=True))
    return round(total / max(sum(weights), MIN_EVIDENCE), 4)
