"""Keep a headline only when it names the company or its ticker."""

from __future__ import annotations

import re

from app.schemas.fundamentals import NewsItem

_STOP = {
    "inc",
    "corp",
    "corporation",
    "ltd",
    "limited",
    "the",
    "co",
    "company",
    "plc",
    "sa",
    "nv",
    "group",
    "holdings",
    "class",
}


def company_tokens(name: str | None) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]+", name or "")
    return [w for w in words if w.lower() not in _STOP and len(w) > 2]


def headline_is_about(symbol: str, name: str | None, title: str, summary: str | None = None) -> bool:
    text = f"{title} {summary or ''}".lower()
    base = symbol.split(".")[0].lower()
    if base and re.search(rf"\b{re.escape(base)}\b", text):
        return True
    tokens = company_tokens(name)
    return bool(tokens) and re.search(rf"\b{re.escape(tokens[0].lower())}\b", text) is not None


def split_headlines(
    symbol: str, name: str | None, items: list[NewsItem]
) -> tuple[list[NewsItem], list[str]]:
    kept: list[NewsItem] = []
    dropped: list[str] = []
    for item in items:
        if headline_is_about(symbol, name, item.title, item.summary):
            kept.append(item)
        else:
            dropped.append(item.title)
    return kept, dropped
