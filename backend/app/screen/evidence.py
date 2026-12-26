"""What the model may base a score on: the annual report, the company description and web pages."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.data.annual_report import _FORMS, _US_FILER
from app.data.filings import _cik_for, _get_json, request_headers
from app.screen.web import Web, plain_text

log = logging.getLogger(__name__)

_PARTS = (("1", 32_000), ("1A", 12_000), ("7", 24_000))  # item of the annual report, characters used
_PAGE_CHARS = 6_000
_PAGES_PER_SEARCH = 2


@dataclass(frozen=True)
class Source:
    title: str
    url: str | None
    text: str


def filing_parts(text: str) -> str:
    """Business, risk factors and management's discussion. The longest match skips the contents page."""
    marks = [
        (m.group(1).upper(), m.start()) for m in re.finditer(r"\bitem\s+(\d{1,2}[a-c]?)\s*[.:]", text, re.I)
    ]
    out = []
    for item, limit in _PARTS:
        spans = [
            text[start : marks[i + 1][1] if i + 1 < len(marks) else len(text)]
            for i, (name, start) in enumerate(marks)
            if name == item
        ]
        if spans:
            out.append(max(spans, key=len)[:limit])
    return "\n\n".join(out) or text[:40_000]


def annual_report_text(symbol: str, cache_dir: Path) -> Source | None:
    base, _, suffix = symbol.partition(".")
    ticker = _US_FILER.get(base) if suffix else base
    try:
        cik = _cik_for(ticker, cache_dir) if ticker else None
        if cik is None:
            return None
        recent = _get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")["filings"]["recent"]
        at = next((i for i, form in enumerate(recent["form"]) if form in _FORMS), None)
        if at is None:
            return None
        number = recent["accessionNumber"][at].replace("-", "")
        folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{number}"
        url = f"{folder}/{recent['primaryDocument'][at]}"
        response = httpx.get(url, headers=request_headers("text/html"), timeout=60)
        response.raise_for_status()
        title = f"Annual report ({recent['form'][at]}) filed {recent['filingDate'][at]}"
        return Source(title, url, filing_parts(plain_text(response.text)))
    except Exception as exc:  # noqa: BLE001 - the screen then says what is missing
        log.warning("annual report text unavailable for %s: %s", symbol, exc)
        return None


def web_sources(web: Web, queries: list[str]) -> list[Source]:
    out: dict[str, Source] = {}
    for query in queries:
        used = 0
        for hit in web.search(query):
            if used == _PAGES_PER_SEARCH:
                break
            if hit.url in out:
                continue
            text = web.read(hit.url)
            if len(text) > 500:
                out[hit.url] = Source(hit.title, hit.url, text[:_PAGE_CHARS])
                used += 1
    return list(out.values())


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def quoted(quote: str, source: int, sources: list[Source]) -> int | None:
    """Position of the source that holds the quote word for word; the model's own pick is tried first."""
    wanted = _letters(quote)
    if len(wanted.split()) < 5:
        return None
    order = [source - 1, *range(len(sources))]
    return next((i for i in order if 0 <= i < len(sources) and wanted in _letters(sources[i].text)), None)
