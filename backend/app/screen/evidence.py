"""What the model may base a score on: the annual report, the company description and web pages."""

from __future__ import annotations

import html
import io
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.data.annual_report import _FORMS, _US_FILER
from app.data.filings import _cik_for, _get_json, request_headers
from app.screen.web import _HEADERS, Web, plain_text

log = logging.getLogger(__name__)

_PARTS = (("1", 32_000), ("1A", 12_000), ("7", 24_000))  # item of the annual report, characters used
_PAGE_CHARS = 6_000
_PAGES_PER_SEARCH = 2
_REPORT_CHARS = 68_000
_TELLING = re.compile(
    r"market share|market leader|competit\w+|largest|installed capacity|key customers|long[- ]term contract|"
    r"barriers? to entry|patent|raw material|cost advantage|industry|demand|supply|cyclical|pricing|"
    r"market size|capital allocation|capital expenditure|order book|return on (?:capital|equity|assets)|"
    r"net interest margin|net debt|exports?|management discussion|segment",
    re.IGNORECASE,
)
_OFF_TOPIC = re.compile(  # rules on share transfers, votes, staff and accounting: the same everywhere
    r"demat|e-voting|scrutinizer|shareholders? grievance|essential indicators|leadership indicators|brsr|"
    r"key managerial personnel|independent directors?|grievance redressal|posh|ind as \d+|registrar",
    re.IGNORECASE,
)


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


def best_pages(pages: list[str], limit: int = _REPORT_CHARS) -> str:
    """The pages that say most about the business, in their own order. A full report is far too long."""
    scores = {}
    for i, page in enumerate(pages):
        topics = {m.lower() for m in _TELLING.findall(page)}
        score = len(topics) - 2 * len({m.lower() for m in _OFF_TOPIC.findall(page)})
        if len(page) > 600 and score > 0:
            scores[i] = score
    chosen, used = [], 0
    for i in sorted(scores, key=lambda i: (-scores[i], i)):
        if used >= limit:
            break
        chosen.append(i)
        used += len(pages[i])
    return "\n\n".join(pages[i] for i in sorted(chosen))[:limit]


def _nse_report(client: httpx.Client, base: str) -> tuple[str, str] | None:
    page = "https://www.nseindia.com/companies-listing/corporate-filings-annual-reports"
    client.get(page)  # sets the cookies the list needs
    found = client.get(
        "https://www.nseindia.com/api/annual-reports",
        params={"index": "equities", "symbol": base},
        headers={"Referer": page},
    ).json()["data"]
    reports = [r for r in found if str(r["fileName"]).lower().endswith(".pdf")]
    if not reports:
        return None
    newest = max(reports, key=lambda r: int(r["toYr"]))
    return f"Annual report {newest['fromYr']}-{newest['toYr']}", newest["fileName"]


def _bse_report(client: httpx.Client, base: str) -> tuple[str, str] | None:
    """For companies listed only on the Bombay exchange; screener.in lists its files, newest first."""
    page = client.get(f"https://www.screener.in/company/{base}/").raise_for_status().text
    part = page[page.find("Annual reports") :]
    link = re.search(r'href="(https://www\.bseindia\.com/[^"]+\.pdf)"[^>]*>\s*[A-Za-z ]+(\d{4})', part)
    return (f"Annual report {link.group(2)}", html.unescape(link.group(1))) if link else None


def _page_text(page: Any) -> str:
    try:
        text = page.extract_text() or ""
    except Exception:  # noqa: BLE001 - one odd page must not cost the whole report
        return ""
    # NFKC: PDFs hold "fi" as one character, which no quote would match
    return " ".join(unicodedata.normalize("NFKC", text).replace("/f_", "f").split())  # "/f_irm" is "firm"


def indian_report_text(symbol: str) -> Source | None:
    """The newest annual report as filed with an Indian exchange."""
    from pypdf import PdfReader  # only needed on the computer that runs the screen

    base, _, suffix = symbol.partition(".")
    if suffix not in ("NS", "BO"):
        return None
    with httpx.Client(headers=_HEADERS, timeout=60, follow_redirects=True) as client:
        for find in (_nse_report, _bse_report):
            try:
                report = find(client, base)
                if report is None:
                    continue
                body = client.get(report[1]).raise_for_status().content
                text = best_pages([_page_text(p) for p in PdfReader(io.BytesIO(body)).pages])
                if text:
                    return Source(*report, text)
            except Exception as exc:  # noqa: BLE001 - the screen then says what is missing
                log.warning("%s for %s: %s: %s", find.__name__, symbol, type(exc).__name__, str(exc)[:120])
    return None


_FORM = r"incorporated|inc|ltd|limited|corporation|corp|company|co|plc"


def names_company(text: str, name: str) -> bool:
    """Searches also return namesakes. A one-word name is often a common word, so it needs "Limited" too."""
    words = [w for w in _letters(name).split() if w != "the" and not re.fullmatch(_FORM, w)]
    if not words:
        return False
    start = " ".join(words[: 3 if len(words) > 2 and words[1] in ("of", "and") else 2])
    ending = rf" (?:{_FORM})" if len(words) == 1 else ""
    return re.search(rf"\b{re.escape(start)}{ending}\b", _letters(text)) is not None


def web_sources(web: Web, queries: list[str], name: str) -> list[Source]:
    out: dict[str, Source] = {}
    for query in queries:
        used = 0
        for hit in web.search(query):
            if used == _PAGES_PER_SEARCH:
                break
            if hit.url in out:
                continue
            text = web.read(hit.url)
            if len(text) > 500 and names_company(text, name):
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
