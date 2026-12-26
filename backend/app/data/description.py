"""Founding year and segment names as written in the data provider's company description.

Used when the better sources (Wikidata, the annual report) have nothing. The descriptions follow a few
fixed patterns; anything that does not fit one of them gives no answer rather than a guess.
"""

from __future__ import annotations

import re

_FOUNDED = re.compile(
    r"\b(?:was|were) (?P<how>founded|established|incorporated) in "
    r"(?P<month>[A-Z][a-z]+ )?(?P<year>1[6-9]\d\d|20\d\d)\b"
)
_COUNTS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_COUNT = "|".join(_COUNTS)
_KIND = r"(?:(?:reportable|operating|business) )*segments"
_LISTED = re.compile(rf"\boperates (?:in|through|as) (?:(?P<count>{_COUNT}) )?{_KIND}[:,] (?P<names>.+)\.$")
_NAMED = re.compile(rf"\boperates (?:in|through) (?:the )?(?P<names>[A-Z].+?) {_KIND}\b")
_MAX_NAME = 70


def founded_in(description: str | None, name: str) -> str | None:
    """ "1961", or "1902 (incorporated)" when the text only gives the year of incorporation."""
    first_word = name.split()[0].lower() if name.split() else ""
    for sentence in reversed(_sentences(description)):
        found = _FOUNDED.search(sentence)
        # The sentence must be about the company itself, not a subsidiary or a product.
        if found and sentence.lower().startswith(("the company ", "it ", f"{first_word} ")):
            when = f"{found['month'] or ''}{found['year']}"
            return f"{when} (incorporated)" if found["how"] == "incorporated" else when
    return None


def segments_in(description: str | None) -> list[str]:
    for sentence in _sentences(description):
        found = _LISTED.search(sentence) or _NAMED.search(sentence)
        if found:
            count = _COUNTS.get(found.groupdict().get("count") or "")
            return _names(found["names"], count)
    return []


def _sentences(text: str | None) -> list[str]:
    return re.split(r"(?<=[a-z0-9)]\.)\s+(?=[A-Z])", " ".join((text or "").split()))


def _names(text: str, count: int | None) -> list[str]:
    """Split "A, B and C, and D". A name can hold an "and" itself, so the stated count must agree."""
    parts = [p.strip() for p in re.split(r"; " if ";" in text else r", ", text)]
    if parts[-1].startswith("and "):
        parts[-1] = parts[-1].removeprefix("and ")
    elif parts[-1].count(" and ") == 1:
        parts[-1:] = parts[-1].split(" and ")
    if len(parts) < 2 or (count is not None and len(parts) != count):
        return []
    return parts if all(p and len(p) <= _MAX_NAME for p in parts) else []
