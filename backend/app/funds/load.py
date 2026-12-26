"""Download new 13F reports from the SEC and match their security codes to tickers.

    python -m app.funds.load                 # the last five quarters of every fund, newest first

Only filings that are not saved yet are downloaded, so the daily job can run this every day.
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from collections.abc import Sequence
from statistics import median
from typing import Any
from xml.etree import ElementTree

import httpx

from app.chat.subject import short_name
from app.config import Settings, get_settings
from app.data.markets import MarketCode
from app.data.universes import names_of
from app.funds.filers import FILERS
from app.funds.store import FundStore

log = logging.getLogger(__name__)

QUARTERS = 5
SEC_PAUSE = 0.2  # seconds; the SEC allows 10 requests a second
FIGI_URL = "https://api.openfigi.com/v3/mapping"
FIGI_BATCH, FIGI_PAUSE = 10, 2.6  # free use without a key: 10 codes a request, 25 requests a minute


def parse_holdings(xml: str) -> list[dict[str, Any]]:
    """Information table -> one row per security and kind, values in US dollars."""
    if re.search(r"<!(DOCTYPE|ENTITY)", xml, re.IGNORECASE):
        raise ValueError("unexpected document type declaration")
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for row in ElementTree.fromstring(xml).iter():
        if row.tag.rsplit("}", 1)[-1] != "infoTable":
            continue
        cell = {c.tag.rsplit("}", 1)[-1]: (c.text or "").strip() for c in row.iter()}
        cusip = cell.get("cusip", "").upper().zfill(9)
        option = cell.get("putCall", "").lower()
        shares_or_bond = "bond" if cell.get("sshPrnamtType") == "PRN" else "shares"
        kind = option if option in ("call", "put") else shares_or_bond
        issuer = cell.get("nameOfIssuer", "")
        entry = merged.setdefault(
            (cusip, kind),
            {"cusip": cusip, "kind": kind, "issuer": issuer, "shares": 0.0, "value": 0.0},
        )
        entry["shares"] += float(cell.get("sshPrnamt") or 0)
        entry["value"] += float(cell.get("value") or 0)
    out = list(merged.values())
    prices = [h["value"] / h["shares"] for h in out if h["kind"] == "shares" and h["shares"] > 0]
    if prices and median(prices) < 1:  # some funds still report thousands, as before 2023
        for h in out:
            h["value"] *= 1000
    return out


class Sec:
    def __init__(self, user_agent: str) -> None:
        self.client = httpx.Client(headers={"User-Agent": user_agent}, timeout=60, follow_redirects=True)

    def get(self, url: str) -> httpx.Response:
        for attempt in range(4):
            time.sleep(SEC_PAUSE * (1 + 10 * attempt))
            r = self.client.get(url)
            if r.status_code not in (429, 500, 502, 503):
                break
        r.raise_for_status()
        return r

    def filings(self, cik: str) -> list[tuple[str, str, str]]:
        """(report date, accession number, filing date), newest first, one per quarter."""
        recent = self.get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()["filings"]["recent"]
        found: dict[str, tuple[str, str, str]] = {}
        columns = (recent[k] for k in ("form", "reportDate", "accessionNumber", "filingDate"))
        for form, report_date, accession, filed in zip(*columns, strict=True):
            if form == "13F-HR":  # amendments are often partial, so the original report is used
                found.setdefault(report_date, (report_date, accession, filed))
        return sorted(found.values(), reverse=True)

    def holdings(self, cik: str, accession: str) -> list[dict[str, Any]]:
        folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
        items = self.get(f"{folder}/index.json").json()["directory"]["item"]
        names = [i["name"] for i in items if i["name"].lower().endswith(".xml")]
        for name in sorted(names, key=lambda n: n.lower() == "primary_doc.xml"):
            text = self.get(f"{folder}/{name}").text
            if "infotable" in text.lower():
                return parse_holdings(text)
        raise ValueError(f"no information table in {accession}")


def load_filings(store: FundStore, sec: Sec) -> tuple[int, int]:
    """(new filings saved, funds that failed)."""
    saved = failed = 0
    for cik, name in FILERS.items():
        try:
            for report_date, accession, filed in sec.filings(cik)[:QUARTERS]:
                if store.has_filing(cik, report_date):
                    continue
                holdings = sec.holdings(cik, accession)
                store.save_filing(cik, report_date, accession, filed, holdings)
                saved += 1
                log.info("%s %s: %d positions", name, report_date, len(holdings))
        except Exception as exc:  # one fund must not stop the others
            log.warning("%s failed: %s", name, exc)
            failed += 1
    return saved, failed


def _tickers_by_name() -> dict[str, str]:
    """Short company name -> ticker for index stocks, without names that two share classes have in common."""
    names = {t: short_name(n) for t, n in names_of(MarketCode.US).items()}
    count = Counter(names.values())
    return {n: t for t, n in names.items() if count[n] == 1}


def match_tickers(store: FundStore, client: httpx.Client, limit: int | None = None) -> int:
    codes = store.unmatched_cusips()[:limit]
    known = _tickers_by_name()
    for i in range(0, len(codes), FIGI_BATCH):
        batch = codes[i : i + FIGI_BATCH]
        # Codes of companies registered outside the US and Canada start with a letter
        jobs = [
            {"idType": "ID_CINS" if c[0].isalpha() else "ID_CUSIP", "idValue": c, "exchCode": "US"}
            for c in batch
        ]
        r = client.post(FIGI_URL, json=jobs)
        if r.status_code == 429:
            time.sleep(60)
            r = client.post(FIGI_URL, json=jobs)
        r.raise_for_status()
        rows = []
        for code, answer in zip(batch, r.json(), strict=True):
            if "error" in answer:  # not a valid code: a typing mistake in the fund's report
                log.warning("%s: %s", code, answer["error"])
            best = (answer.get("data") or [{}])[0]
            ticker = (best.get("ticker") or "").replace("/", "-")
            if not ticker:  # the service has gaps, also for large companies
                ticker = known.get(short_name(store.issuer(code)), "")
            rows.append((code, ticker, best.get("name") or ""))
        store.save_tickers(rows)
        if i // FIGI_BATCH % 25 == 24:
            log.info("%d of %d security codes matched", i + len(batch), len(codes))
        time.sleep(FIGI_PAUSE)
    return len(codes)


def refresh_funds(settings: Settings, max_codes: int | None = None) -> str:
    store = FundStore(settings)
    try:
        saved, failed = load_filings(store, Sec(settings.sec_user_agent))
        with httpx.Client(timeout=60) as client:
            matched = match_tickers(store, client, max_codes)
    finally:
        store.close()
    return f"{saved} new fund reports, {failed} funds failed, {matched} security codes looked up"


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log.info(refresh_funds(get_settings()))


if __name__ == "__main__":
    main()
