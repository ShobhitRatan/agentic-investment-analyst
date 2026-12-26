"""Company profile for the top of the company page, joined from three sources.

Provider: description, headquarters, headline figures. Wikidata: founding date. SEC: sales split and
major customers. Each part can be missing without losing the others; the provider's description then
supplies the founding year and the names of the segments.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import date
from pathlib import Path

import httpx

from app.data.annual_report import latest_annual_report
from app.data.description import founded_in, segments_in
from app.data.filings import _cik_for
from app.data.markets import MarketCode, resolve_ticker
from app.data.service import MarketDataService
from app.schemas.company import CompanyFacts, CompanyProfile

log = logging.getLogger(__name__)

_WIKIDATA = "https://query.wikidata.org/sparql"
# No contact details: SEC_USER_AGENT, which may hold an email address, is only for the SEC.
_WIKIDATA_HEADERS = {"User-Agent": "InvestmentAnalysisAgent/1.0", "Accept": "application/json"}
_CACHE_SECONDS = 60 * 24 * 60 * 60
_QUERY = """
SELECT ?company ?companyLabel ?time ?precision WHERE {
  %s
  ?company p:P571/psv:P571 ?value .
  ?value wikibase:timeValue ?time ; wikibase:timePrecision ?precision .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en" . }
} LIMIT 20
"""


async def build_profile(
    raw_ticker: str, service: MarketDataService, market: MarketCode | None = None
) -> CompanyProfile:
    ticker = resolve_ticker(raw_ticker, market)
    cache_dir = service.settings.data_dir
    facts, report = await asyncio.gather(
        _facts(ticker.symbol, service, ticker.market),
        asyncio.to_thread(latest_annual_report, ticker.symbol, cache_dir),
    )
    founded = source = None
    segments: list[str] = []
    if facts is not None and (facts.quote_type or "EQUITY").upper() == "EQUITY" and facts.name:
        founded, source = (
            await asyncio.to_thread(founding_date, ticker.symbol, facts.name, cache_dir),
            "Wikidata",
        )
        if founded is None:
            founded, source = founded_in(facts.description, facts.name), "Yahoo Finance"
        if report is None or not report.business_lines:
            segments = segments_in(facts.description)
    return CompanyProfile(
        symbol=ticker.symbol,
        facts=facts,
        founded=founded,
        founded_source=source if founded else None,
        segments=segments,
        annual_report=report,
    )


async def _facts(symbol: str, service: MarketDataService, market: MarketCode) -> CompanyFacts | None:
    try:
        return await service.get_company_facts(symbol, market)
    except Exception as exc:  # noqa: BLE001 - the annual report can still be shown
        log.warning("company facts unavailable for %s: %s", symbol, exc)
        return None


def founding_date(symbol: str, name: str, cache_dir: Path) -> str | None:
    path = cache_dir / "founded.json"
    try:
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        saved = known.get(symbol)
        if saved and time.time() - saved["at"] < _CACHE_SECONDS:
            return str(saved["founded"]) if saved["founded"] else None
        found = _lookup(symbol, name, cache_dir)
        known[symbol] = {"founded": found, "at": time.time()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(known), encoding="utf-8")
        return found
    except Exception as exc:  # noqa: BLE001 - optional fact
        log.warning("founding date unavailable for %s: %s", symbol, exc)
        return None


def _lookup(symbol: str, name: str, cache_dir: Path) -> str | None:
    base = re.sub(r"[^A-Z0-9&-]", "", symbol.split(".")[0])
    by_ticker = (
        f'{{ ?company p:P414/pq:P249 "{base}" }} UNION {{ ?company wdt:P249 "{base}" }}'  # exchange listing
    )
    cik = None if "." in symbol else _cik_for(symbol, cache_dir)
    for where, exact in ((f'?company wdt:P5531 "{cik}" .', True), (by_ticker, False)):
        if exact and cik is None:
            continue
        response = httpx.get(
            _WIKIDATA,
            params={"query": _QUERY % where, "format": "json"},
            headers=_WIKIDATA_HEADERS,
            timeout=12,
        )
        response.raise_for_status()
        rows = [
            {key: str(cell["value"]) for key, cell in row.items()}
            for row in response.json()["results"]["bindings"]
        ]
        # The same ticker is used by different companies on different exchanges, so the name must agree.
        rows = [r for r in rows if exact or _same_company(name, r.get("companyLabel", ""))]
        if rows:
            earliest = min(rows, key=lambda r: r["time"])
            return _written(earliest["time"], int(earliest["precision"]))
    return None


def _same_company(a: str, b: str) -> bool:
    first = [re.findall(r"[a-z0-9]+", text.lower().removeprefix("the "))[:1] for text in (a, b)]
    return bool(first[0]) and first[0] == first[1]


def _written(value: str, precision: int) -> str | None:
    """Wikidata precision: 9 year, 10 month, 11 day. Anything coarser is not a founding date."""
    if precision < 9:
        return None
    day = date.fromisoformat(value.lstrip("+")[:10])
    if precision >= 11:
        return f"{day:%B} {day.day}, {day.year}"
    return f"{day:%B %Y}" if precision == 10 else str(day.year)
