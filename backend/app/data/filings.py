"""Latest US filing snapshot from the SEC. A failed fetch leaves the analysis running."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from app.config import get_settings
from app.schemas.analysis import FilingSnapshot

log = logging.getLogger(__name__)

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_FACTS = (
    ("RevenueFromContractWithCustomerExcludingAssessedTax", "revenue"),
    ("Revenues", "revenue"),
    ("NetIncomeLoss", "net income"),
    ("Assets", "assets"),
    ("StockholdersEquity", "equity"),
)


def request_headers(accept: str = "application/json") -> dict[str, str]:
    contact = get_settings().sec_contact_email
    agent = "AgenticInvestmentAnalyst/1.0" + (f" ({contact})" if contact else "")
    return {"User-Agent": agent, "Accept": accept}


def latest_us_filing(symbol: str, cache_dir: Path) -> FilingSnapshot | None:
    try:
        cik = _cik_for(symbol, cache_dir)
        if cik is None:
            return None
        submissions = _get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
        recent = submissions.get("filings", {}).get("recent", {})
        form, filed, accession = _latest_form(recent)
        if not form or not filed or not accession:
            return None
        facts = _facts(cik)
        accession_path = accession.replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession_path}/{accession}-index.html"
        bits = [f"{label} {value:,.0f}" for label, value in facts.items()]
        summary = f"Latest {form} filed {filed}."
        if bits:
            summary += " Reported " + ", ".join(bits) + "."
        return FilingSnapshot(form=form, filed=filed, url=url, facts=facts, summary=summary)
    except Exception as exc:
        log.warning("SEC filing snapshot unavailable for %s: %s", symbol, exc)
        return None


def us_company_title(symbol: str, cache_dir: Path) -> str | None:
    """SEC company name, used when Yahoo fundamentals are unavailable."""
    row = _ticker_row(symbol, cache_dir)
    title = str(row.get("title") or "").strip() if row else ""
    return title or None


def _cik_for(symbol: str, cache_dir: Path) -> str | None:
    row = _ticker_row(symbol, cache_dir)
    if row is None or row.get("cik_str") is None:
        return None
    return f"{int(row['cik_str']):010d}"


def _ticker_row(symbol: str, cache_dir: Path) -> dict[str, Any] | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "sec_company_tickers.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = _get_json(_TICKERS_URL)
        path.write_text(json.dumps(payload), encoding="utf-8")
    wanted = symbol.split(".")[0].upper()
    for row in payload.values():
        if isinstance(row, dict) and str(row.get("ticker", "")).upper() == wanted:
            return row
    return None


def _latest_form(recent: dict[str, Any]) -> tuple[str | None, date | None, str | None]:
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    accessions = recent.get("accessionNumber") or []
    for form, filed, accession in zip(forms, dates, accessions, strict=False):
        if form in {"10-K", "10-Q", "20-F", "40-F"}:
            return str(form), date.fromisoformat(str(filed)), str(accession)
    return None, None, None


def _facts(cik: str) -> dict[str, float]:
    payload = _get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
    us_gaap = payload.get("facts", {}).get("us-gaap", {})
    out: dict[str, float] = {}
    for concept, label in _FACTS:
        if label in out:
            continue
        units = (us_gaap.get(concept) or {}).get("units", {})
        rows = units.get("USD") or []
        annual = [
            r
            for r in rows
            if r.get("form") in {"10-K", "20-F", "40-F"} and r.get("fp") == "FY" and r.get("val") is not None
        ]
        pool = annual or [r for r in rows if r.get("val") is not None]
        chosen = max(pool, key=lambda r: str(r.get("end") or "")) if pool else None
        if chosen is not None:
            out[label] = float(chosen["val"])
    return out


def _get_json(url: str) -> dict[str, Any]:
    response = httpx.get(url, headers=request_headers(), timeout=20)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError(f"unexpected SEC response from {url}")
    return data
