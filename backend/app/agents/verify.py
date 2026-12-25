"""Deterministic check that every number in LLM-written text comes from the tool results.

A number passes if it equals some tool value (or that value x 100, for percentages) after
rounding to the number of decimals written. Small integers and common window lengths
(14, 20, 50, 200, ...) are always allowed. This catches invented and mis-copied numbers; it
cannot catch a real number attached to the wrong label.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterable
from typing import Any

from app.agents import tools

# Integers that appear as labels (RSI 14, SMA 200, 21 sessions, 12M, ...), not as results.
STRUCTURAL = {
    float(n) for n in (*range(0, 11), 12, 14, 20, 21, 26, 30, 50, 52, 60, 63, 70, 90, 100, 120, 126, 200, 252)
}
CONSTANTS = {
    tools.NO_MODEL_CONFIDENCE_FACTOR,
    tools.EARNINGS_CONFIDENCE_CAP,
    tools.SHORT_HISTORY_CONFIDENCE_CAP,
    tools.REWARD_TO_RISK,
    tools.VOL_OUTLOOK_ACT_PROB,
    tools.VOL_OUTLOOK_MIN_ACCURACY,
    tools.VOL_OUTLOOK_SIZE_FACTOR,
    *(w for w in tools.TECHNICAL_WEIGHTS.values()),
}

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ][\d:.]+Z?)?\b")
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")


def collect_numbers(obj: Any, out: set[float] | None = None) -> set[float]:
    """Every numeric value in a nested structure, plus abs and x100 forms."""
    out = set() if out is None else out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        v = float(obj)
        out.update({v, abs(v), v * 100, abs(v) * 100})
    elif isinstance(obj, dict):
        for value in obj.values():
            collect_numbers(value, out)
    elif isinstance(obj, (list, tuple, set)):
        for value in obj:
            collect_numbers(value, out)
    return out


def allowed_numbers(*sources: Any) -> set[float]:
    allowed = set(CONSTANTS)
    for source in sources:
        collect_numbers(source, allowed)
    return allowed


def verify_numbers(text: str, allowed: Iterable[float]) -> list[str]:
    """Issues found in `text`; an empty list means every number is backed by a tool result."""
    values = sorted(set(allowed))
    issues: list[str] = []
    for m in _NUMBER.finditer(_DATE.sub(" ", text)):
        whole, frac = m.group(1).replace(",", ""), m.group(2) or ""
        value = float(whole + frac)
        decimals = len(frac) - 1 if frac else 0
        if not frac and value in STRUCTURAL:
            continue
        tolerance = 0.5 * 10**-decimals + 1e-9
        if not _near(values, value, tolerance):
            issues.append(f"'{m.group(0)}' does not match any tool result")
    return issues


def _near(sorted_values: list[float], value: float, tolerance: float) -> bool:
    i = bisect.bisect_left(sorted_values, value - tolerance)
    return i < len(sorted_values) and sorted_values[i] <= value + tolerance
