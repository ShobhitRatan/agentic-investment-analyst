"""Choose the better of several model-written drafts with fixed rules (no model judges another)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from app.agents.verify import verify_numbers

# Price predictions and personal advice, which the tools give no basis for.
_PREDICTION = re.compile(
    r"\b(?:(?:likely|expected|set|poised|bound) to (?:rise|fall|gain|climb|drop|increase|decrease|decline|"
    r"outperform|continue)|will (?:rise|fall|climb|drop|go up|go down|outperform|continue))\b",
    re.IGNORECASE,
)
_ADVICE = re.compile(
    r"\b(?:guaranteed?|(?:you|investors) should|we recommend|(?:buy|sell) now)\b", re.IGNORECASE
)
_ABOUT_VOLATILITY = re.compile(r"\bvolatility (?:is )?$", re.IGNORECASE)
_ACTIONS = {"buy", "sell", "hold"}
MIN_WORDS, MAX_WORDS = 40, 150


def draft_issues(text: str, allowed: Iterable[float], volatility_outlook: bool = False) -> list[str]:
    """Reasons a draft must not be shown; empty if it is fine. With a volatility outlook, the draft may
    say where volatility is heading (verify_labeled_claims checks the direction), but never the price."""
    issues = verify_numbers(text, allowed)
    if not text.strip():
        issues.append("empty")
    found = [
        m
        for m in _PREDICTION.finditer(text)
        if not (volatility_outlook and _ABOUT_VOLATILITY.search(text[: m.start()]))
    ]
    if first := next(iter(found), None) or _ADVICE.search(text):
        issues.append(f"prediction or advice: '{first.group(0)}'")
    return issues


def draft_score(text: str, action: str, drivers: Sequence[str]) -> int:
    """Higher is better: states the signal, explains its biggest drivers, names a risk, fits the length.
    `drivers` are component names, largest first."""
    words = re.findall(r"[a-z]+", text.lower())
    score = 2 * (action in words) - 2 * len(_ACTIONS.difference({action}).intersection(words))
    for weight, driver in zip((3, 2, 1), drivers, strict=False):
        score += weight * any(w.startswith(driver.lower()) for w in words)
    score += any(w.startswith("risk") for w in words)
    return score + 2 * (MIN_WORDS <= len(text.split()) <= MAX_WORDS)
