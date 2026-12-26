"""Deterministic check that every number in LLM-written text comes from the tool results.

A number passes if it equals some tool value (or that value x 100, for percentages) after
rounding to the number of decimals written. Small integers and common window lengths
(14, 20, 50, 200, ...) are always allowed. This catches invented and mis-copied numbers; it
cannot catch a real number attached to the wrong label.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterable, Mapping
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
_UNIT = re.compile(r"\s*(lakh crore|trillion|billion|million|crore|lakh)\b", re.IGNORECASE)
_UNITS = {"lakh crore": 1e12, "trillion": 1e12, "billion": 1e9, "million": 1e6, "crore": 1e7, "lakh": 1e5}
_VOLATILITY_HEADING = re.compile(
    r"(?P<odds>%\s+(?:probability|chance) that (?:[\w-]+ ){0,2})?\bvolatility "
    r"(?:will|(?:is )?(?:likely|expected|set|poised|bound) to) "
    r"(?:(?P<up>rise|increase|climb|go up)|fall|drop|decline|decrease|go down|ease)\b",
    re.IGNORECASE,
)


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


def _collect_years(obj: Any, out: set[float]) -> None:
    if isinstance(obj, str):
        out.update(float(year) for year in re.findall(r"\b(20\d{2})\b", obj))
    elif isinstance(obj, dict):
        for value in obj.values():
            _collect_years(value, out)
    elif isinstance(obj, (list, tuple, set)):
        for value in obj:
            _collect_years(value, out)


def allowed_numbers(*sources: Any) -> set[float]:
    allowed = set(CONSTANTS)
    for source in sources:
        collect_numbers(source, allowed)
        _collect_years(source, allowed)
    return allowed


_LABELED = (
    (re.compile(r"fundamental score[^0-9+\-]{0,28}([+\-]?\d+(?:\.\d+)?)", re.I), "fundamental", "score"),
    (re.compile(r"technical score[^0-9+\-]{0,28}([+\-]?\d+(?:\.\d+)?)", re.I), "technical", "score"),
    (re.compile(r"sentiment score[^0-9+\-]{0,28}([+\-]?\d+(?:\.\d+)?)", re.I), "sentiment", "score"),
    (re.compile(r"composite score[^0-9+\-]{0,28}([+\-]?\d+(?:\.\d+)?)", re.I), "decision", "score"),
    (re.compile(r"\bP/E\b[^0-9+\-]{0,16}([+\-]?\d+(?:\.\d+)?)", re.I), "fundamental", "trailing_pe"),
    (re.compile(r"\bRSI(?:\(14\))?[^0-9+\-]{0,16}([+\-]?\d+(?:\.\d+)?)", re.I), "technical", "rsi14"),
    (
        re.compile(
            r"([+\-]?\d+(?:\.\d+)?)\s*%?\s*(?:probability|chance) of (?:an? )?(?:volatility )?eas(?:e|ing)",
            re.I,
        ),
        "forecast",
        "p_ease",
    ),
    (
        re.compile(r"([+\-]?\d+(?:\.\d+)?)\s*%?\s*(?:probability|chance) of volatility rising", re.I),
        "forecast",
        "p_rise",
    ),
)


def _field_value(state: Mapping[str, Any], section: str, field: str) -> float | None:
    raw = state.get(section) or {}
    if field == "trailing_pe":
        raw = raw.get("metrics") or {}
    if field in {"p_rise", "p_ease"}:
        outlook = raw.get("vol_outlook") or {}
        rise = outlook.get("p_rise")
        if not isinstance(rise, (int, float)):
            return None
        return float(rise) if field == "p_rise" else 1 - float(rise)
    value = raw.get(field)
    return float(value) if isinstance(value, (int, float)) else None


def _matches_measure(written: str, expected: float) -> bool:
    value = float(written)
    decimals = len(written.split(".")[1]) if "." in written else 0
    tolerance = 0.5 * 10**-decimals + 1e-9
    forms = {expected, abs(expected), expected * 100, abs(expected) * 100}
    return any(abs(value - form) <= tolerance for form in forms)


def verify_labeled_claims(text: str, state: Mapping[str, Any]) -> list[str]:
    """A real number still fails when the sentence attaches it to the wrong measure."""
    issues: list[str] = []
    for pattern, section, field in _LABELED:
        expected = _field_value(state, section, field)
        if expected is None:
            continue
        for match in pattern.finditer(text):
            written = match.group(1)
            if not _matches_measure(written, expected):
                issues.append(f"'{written}' is not the {section} {field} ({expected:.4g})")
    issues.extend(_volatility_direction_claims(text, state))
    return issues


def _volatility_direction_claims(text: str, state: Mapping[str, Any]) -> list[str]:
    """A percent next to 'eases' or 'rises' must be that outlook probability."""
    p_ease = _field_value(state, "forecast", "p_ease")
    p_rise = _field_value(state, "forecast", "p_rise")
    if p_ease is None or p_rise is None:
        return []
    issues: list[str] = []
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*%", text):
        # Only the probability itself, not a nearby accuracy or volatility level.
        clause = text[match.start() : match.end() + 70].lower()
        if not re.match(r"\d+(?:\.\d+)?\s*%\s+(?:probability|chance)\b", clause):
            continue
        ease = re.search(r"\beas(?:e|es|ing)\b", clause) is not None
        rise = re.search(r"\bris(?:e|es|ing)\b", clause) is not None
        written = match.group(1)
        if ease and not rise and not _matches_measure(written, p_ease):
            issues.append(f"'{written}' is not the forecast p_ease ({p_ease:.1%})")
        elif rise and not ease and not _matches_measure(written, p_rise):
            issues.append(f"'{written}' is not the forecast p_rise ({p_rise:.1%})")
    for match in _VOLATILITY_HEADING.finditer(text):
        # "a 16% chance that volatility will rise" is a probability, checked above, not a direction.
        if not match["odds"] and (match["up"] is not None) != (p_rise > 0.5):
            issues.append(f"'{match.group(0)}' is not the direction of the volatility outlook")
    return list(dict.fromkeys(issues))


def verify_numbers(text: str, allowed: Iterable[float]) -> list[str]:
    """Issues found in `text`; an empty list means every number is backed by a tool result."""
    values = sorted(set(allowed))
    issues: list[str] = []
    text = _DATE.sub(" ", text)
    for m in _NUMBER.finditer(text):
        whole, frac = m.group(1).replace(",", ""), m.group(2) or ""
        value = float(whole + frac)
        decimals = len(frac) - 1 if frac else 0
        if not frac and value in STRUCTURAL:
            continue
        tolerance = 0.5 * 10**-decimals + 1e-9
        unit = _UNIT.match(text, m.end())
        scale = _UNITS[unit.group(1).lower()] if unit else 1.0  # "28.3 billion" for 28318750720
        if not _near(values, value, tolerance) and not _near(values, value * scale, tolerance * scale):
            issues.append(f"'{m.group(0)}' does not match any tool result")
    return issues


def _near(sorted_values: list[float], value: float, tolerance: float) -> bool:
    i = bisect.bisect_left(sorted_values, value - tolerance)
    return i < len(sorted_values) and sorted_values[i] <= value + tolerance
