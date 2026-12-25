from datetime import date, datetime

import pytest

from app.agents.sentiment import BATCH_SIZE, average_labels, label_headlines, sentiment_score, to_label

from .agent_helpers import ScriptedLLM

TODAY = date(2026, 12, 24)
NOW = datetime(2026, 12, 24, 9)


def test_newer_headlines_count_more() -> None:
    old = datetime(2026, 11, 1)
    assert sentiment_score([1.0] * 4 + [-1.0] * 4, [NOW] * 4 + [old] * 4, TODAY) > 0.9
    assert sentiment_score([1.0, -1.0], [NOW, NOW], TODAY) == 0


def test_little_or_stale_news_cannot_give_a_strong_score() -> None:
    assert sentiment_score([1.0], [NOW], TODAY) == pytest.approx(1 / 3, abs=1e-4)
    assert sentiment_score([-1.0] * 5, [datetime(2026, 9, 1)] * 5, TODAY) > -0.01
    assert sentiment_score([1.0] * 3, [NOW] * 3, TODAY) == 1
    assert sentiment_score([1.0], [None], TODAY) == pytest.approx(0.5 / 3, abs=1e-4)


async def test_long_lists_are_labeled_in_batches_and_miscounts_are_rejected() -> None:
    n = BATCH_SIZE + 2
    script = {"HeadlineLabels": [{"labels": ["positive"] * BATCH_SIZE}, {"labels": ["negative"] * 2}]}
    labels, error = await label_headlines(ScriptedLLM(script), ["x"] * n, "AAPL stock", {})
    assert error is None and labels == ["positive"] * BATCH_SIZE + ["negative"] * 2
    short = ScriptedLLM({"HeadlineLabels": [{"labels": ["positive"]}]})
    labels, error = await label_headlines(short, ["x", "y"], "AAPL stock", {})
    assert labels is None and error == "sentiment: expected 2 labels, got 1"


def test_two_models_are_averaged() -> None:
    values = average_labels(
        [["positive", "positive", "positive", "neutral"], ["positive", "neutral", "negative", "negative"]]
    )
    assert values == [1.0, 0.5, 0.0, -0.5]
    assert [to_label(v) for v in values] == ["positive", "positive", "neutral", "negative"]
