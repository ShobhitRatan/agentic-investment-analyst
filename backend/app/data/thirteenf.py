"""Quarterly 13F holdings for the large US investors followed by the funds pages."""

from __future__ import annotations

import io
import json
import logging
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import httpx

from app.data.filings import request_headers

log = logging.getLogger(__name__)

_ACCEPT = "application/json, application/xml, text/xml, */*"
_NOTE = (
    "From 13F reports, which large US investors file up to 45 days after each quarter. "
    "They list US-listed shares only, not short positions or cash. Funds may have traded since."
)

# CIK and display name, matching the followed-investor list on the funds page.
FUNDS: list[tuple[str, str]] = [
    ("0001376879", "AKO Capital"),
    ("0001112520", "Akre Capital"),
    ("0001541617", "Altimeter Capital"),
    ("0001777813", "Atreides Management"),
    ("0001948899", "Avala Global"),
    ("0001033475", "Avenir Corp"),
    ("0001017918", "Baron Capital"),
    ("0001061768", "Baupost Group"),
    ("0001345929", "Brown Advisory"),
    ("0001697591", "CAS Investment Partners"),
    ("0001135730", "Coatue Management"),
    ("0001747057", "D1 Capital"),
    ("0001671657", "Dorsey Asset Management"),
    ("0001536411", "Duquesne Family Office"),
    ("0001798849", "Durable Capital"),
    ("0001579254", "East Coast Asset Management"),
    ("0001581811", "Egerton Capital"),
    ("0001166559", "Gates Foundation Trust"),
    ("0001641864", "Giverny Capital"),
    ("0001138995", "Glenview Capital"),
    ("0001484150", "Lindsell Train"),
    ("0001061165", "Lone Pine Capital"),
    ("0000934639", "Maverick Capital"),
    ("0001034524", "Polen Capital"),
    ("0001320769", "Praesidium Investment Management"),
    ("0001720792", "Ruane, Cunniff & Goldfarb"),
    ("0001592643", "Select Equity Group"),
    ("0001517857", "Soroban Capital"),
    ("0001960830", "SurgoCap Partners"),
    ("0000080255", "T. Rowe Price Associates"),
    ("0001897612", "T. Rowe Price Investment Management"),
    ("0001647251", "TCI Fund Management"),
    ("0001697868", "Valley Forge Capital"),
    ("0001103804", "Viking Global"),
    ("0001061186", "WCM Investment Management"),
    ("0001387322", "Whale Rock Capital"),
]


def _cache_path(cache_dir: Path) -> Path:
    return cache_dir / "thirteenf" / "book.json"


def _get(url: str) -> httpx.Response:
    response = httpx.get(url, headers=request_headers(_ACCEPT), timeout=40, follow_redirects=True)
    response.raise_for_status()
    return response


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_information_table(xml_text: str) -> list[dict[str, Any]]:
    """Parse a 13F information table. Rows with a put/call flag are skipped."""
    root = ElementTree.fromstring(xml_text)
    rows: list[dict[str, Any]] = []
    for node in root.iter():
        if _local(node.tag) != "infoTable":
            continue
        fields = {_local(child.tag): child for child in node}
        put_call = fields.get("putCall")
        if put_call is not None and (put_call.text or "").strip():
            continue
        shares_node = fields.get("shrsOrPrnAmt")
        shares = 0.0
        if shares_node is not None:
            for child in shares_node:
                if _local(child.tag) == "sshPrnamt" and child.text:
                    shares = float(child.text)
        value_node = fields.get("value")
        cusip_node = fields.get("cusip")
        name_node = fields.get("nameOfIssuer")
        if cusip_node is None or not cusip_node.text:
            continue
        rows.append(
            {
                "cusip": cusip_node.text.strip().upper(),
                "issuer": (name_node.text or "").strip() if name_node is not None else "",
                "value": float(value_node.text) if value_node is not None and value_node.text else 0.0,
                "shares": shares,
            }
        )
    implied = sorted(row["value"] / row["shares"] for row in rows if row["shares"] > 0 and row["value"] > 0)
    # Some filers still report value in thousands. A median price under $1 means that happened.
    if implied and implied[len(implied) // 2] < 1:
        for row in rows:
            row["value"] *= 1000
    return rows


def _cusip_map(cache_dir: Path) -> dict[str, str]:
    path = cache_dir / "thirteenf" / "cusips.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload:
            return {str(k): str(v) for k, v in payload.items()}
    mapping: dict[str, str] = {}
    # Recent fails-to-deliver files list CUSIP and ticker together.
    for name in ("cnsfails202512b.zip", "cnsfails202512a.zip", "cnsfails202511b.zip", "cnsfails202511a.zip"):
        url = f"https://www.sec.gov/files/data/fails-deliver-data/{name}"
        try:
            raw = _get(url).content
        except Exception as exc:  # noqa: BLE001
            log.info("13F: CUSIP file %s unavailable (%s)", name, exc)
            continue
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            text = archive.read(archive.namelist()[0]).decode("latin-1")
        for line in text.splitlines()[1:]:
            parts = line.split("|")
            if len(parts) < 3:
                continue
            cusip, symbol = parts[1].strip().upper(), parts[2].strip().upper()
            if cusip and symbol and symbol.replace(".", "").isalnum():
                mapping[cusip] = symbol
        if mapping:
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping), encoding="utf-8")
    return mapping


def _filings(cik: str, limit: int = 6) -> list[dict[str, str]]:
    payload = _get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
    recent = payload.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for i, form in enumerate(forms):
        if form not in {"13F-HR", "13F-HR/A"}:
            continue
        report = str(recent.get("reportDate", [""])[i])
        if not report or report in seen:
            continue
        seen.add(report)
        found.append(
            {
                "report_date": report,
                "filed": str(recent.get("filingDate", [""])[i]),
                "accession": str(recent.get("accessionNumber", [""])[i]),
            }
        )
        if len(found) >= limit:
            break
    return found


def _information_table(cik: str, accession: str) -> str:
    bare = accession.replace("-", "")
    index = _get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{bare}/index.json").json()
    names = [item.get("name", "") for item in index.get("directory", {}).get("item", [])]
    xml_names = [name for name in names if name.lower().endswith(".xml")]
    preferred = [name for name in xml_names if "info" in name.lower() or "table" in name.lower()]
    for name in preferred + xml_names:
        text = _get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{bare}/{name}").text
        if "infoTable" in text or "informationTable" in text:
            return text
    raise ValueError(f"no 13F information table in {accession}")


def _aggregate(rows: list[dict[str, Any]], cusips: dict[str, str]) -> dict[str, dict[str, Any]]:
    by_symbol: dict[str, dict[str, Any]] = {}
    for row in rows:
        symbol = cusips.get(row["cusip"])
        key = symbol or row["cusip"]
        current = by_symbol.setdefault(
            key,
            {"symbol": symbol, "name": row["issuer"].title(), "value": 0.0, "shares": 0.0},
        )
        current["value"] += row["value"]
        current["shares"] += row["shares"]
        if row["issuer"] and (not current["name"] or current["name"] == key):
            current["name"] = row["issuer"].title()
    return by_symbol


def refresh_book(cache_dir: Path) -> dict[str, Any]:
    """Download the followed funds' recent 13F reports and write the combined book."""
    cusips = _cusip_map(cache_dir)
    funds: list[dict[str, Any]] = []
    for cik, name in FUNDS:
        try:
            filings = _filings(cik)
            quarters = []
            for filing in filings:
                xml_text = _information_table(cik, filing["accession"])
                holdings = _aggregate(parse_information_table(xml_text), cusips)
                quarters.append({**filing, "holdings": holdings})
                time.sleep(0.12)
            if quarters:
                funds.append({"id": cik, "name": name, "quarters": quarters})
        except Exception as exc:  # noqa: BLE001 - one fund should not block the rest
            log.warning("13F: %s unavailable (%s)", name, exc)
        time.sleep(0.12)
    report_dates = [fund["quarters"][0]["report_date"] for fund in funds if fund["quarters"]]
    book = {
        "built_at": datetime.now(UTC).isoformat(),
        "report_date": max(report_dates) if report_dates else None,
        "funds": funds,
        "note": _NOTE,
    }
    path = _cache_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(book), encoding="utf-8")
    return book


def peek_book(cache_dir: Path) -> dict[str, Any] | None:
    path = _cache_path(cache_dir)
    if not path.exists():
        return None
    book = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(book, dict) and book.get("funds"):
        return book
    return None


def load_book(cache_dir: Path, refresh: bool = False) -> dict[str, Any] | None:
    cached = None if refresh else peek_book(cache_dir)
    if cached is not None:
        return cached
    try:
        return refresh_book(cache_dir)
    except Exception as exc:  # noqa: BLE001
        log.warning("13F book unavailable: %s", exc)
        return peek_book(cache_dir)


def fund_counts(book: dict[str, Any] | None) -> dict[str, int] | None:
    if not book:
        return None
    counts: dict[str, int] = {}
    for fund in book.get("funds", []):
        quarters = fund.get("quarters") or []
        if not quarters:
            continue
        for symbol, row in quarters[0]["holdings"].items():
            if row.get("symbol") and row.get("shares", 0) > 0:
                counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def overview(book: dict[str, Any]) -> dict[str, Any]:
    funds_out = []
    popular: dict[str, dict[str, Any]] = {}
    moves: dict[str, dict[str, Any]] = {}
    for fund in book.get("funds", []):
        quarters = fund.get("quarters") or []
        if not quarters:
            continue
        latest = quarters[0]
        total = sum(row["value"] for row in latest["holdings"].values())
        funds_out.append(
            {
                "id": fund["id"],
                "name": fund["name"],
                "value": total,
                "report_date": latest["report_date"],
            }
        )
        previous = quarters[1]["holdings"] if len(quarters) > 1 else {}
        for symbol, row in latest["holdings"].items():
            if not row.get("symbol"):
                continue
            item = popular.setdefault(symbol, {"symbol": symbol, "name": row["name"], "funds": 0, "value": 0.0})
            item["funds"] += 1
            item["value"] += row["value"]
            before = previous.get(symbol)
            move = moves.setdefault(symbol, {"symbol": symbol, "name": row["name"], "bought": 0, "sold": 0})
            if before is None or row["shares"] > before.get("shares", 0):
                move["bought"] += 1
            elif row["shares"] < before.get("shares", 0):
                move["sold"] += 1
        for symbol, row in previous.items():
            if row.get("symbol") and symbol not in latest["holdings"]:
                move = moves.setdefault(symbol, {"symbol": symbol, "name": row["name"], "bought": 0, "sold": 0})
                move["sold"] += 1
    popular_rows = sorted(popular.values(), key=lambda row: (row["funds"], row["value"]), reverse=True)[:15]
    move_rows = sorted(moves.values(), key=lambda row: abs(row["bought"] - row["sold"]), reverse=True)[:12]
    funds_out.sort(key=lambda row: row["name"])
    return {
        "report_date": book.get("report_date"),
        "funds": funds_out,
        "popular": popular_rows,
        "moves": move_rows,
        "note": book.get("note") or _NOTE,
    }


def fund_detail(book: dict[str, Any], fund_id: str) -> dict[str, Any] | None:
    fund = next((item for item in book.get("funds", []) if item["id"] == fund_id), None)
    if fund is None or not fund.get("quarters"):
        return None
    latest = fund["quarters"][0]
    previous = fund["quarters"][1]["holdings"] if len(fund["quarters"]) > 1 else {}
    total = sum(row["value"] for row in latest["holdings"].values()) or 1.0
    prev_total = sum(row["value"] for row in previous.values()) or 1.0
    holdings = []
    for key, row in latest["holdings"].items():
        before = previous.get(key)
        holdings.append(
            {
                "symbol": row.get("symbol"),
                "name": row["name"],
                "value": row["value"],
                "share": row["value"] / total,
                "previous_share": (before["value"] / prev_total) if before else 0.0,
            }
        )
    holdings.sort(key=lambda row: row["value"], reverse=True)
    holdings = holdings[:15]
    history = []
    for quarter in reversed(fund["quarters"]):
        history.append(
            {
                "report_date": quarter["report_date"],
                "value": sum(row["value"] for row in quarter["holdings"].values()),
                "positions": len(quarter["holdings"]),
            }
        )
    return {
        "id": fund["id"],
        "name": fund["name"],
        "report_date": latest["report_date"],
        "filed": latest["filed"],
        "holdings": holdings,
        "history": history,
    }


def ticker_holders(book: dict[str, Any], ticker: str) -> dict[str, Any]:
    symbol = ticker.upper()
    # 13F reports cover US-listed shares. NSE and BSE symbols are outside that set.
    if symbol.endswith((".NS", ".BO")):
        return {
            "symbol": symbol,
            "us_symbol": None,
            "funds_tracked": len(book.get("funds", [])),
            "known": False,
            "holders": [],
            "past_holders": [],
            "history": [],
            "note": "13F reports cover US-listed shares only.",
        }
    holders = []
    past = []
    history_map: dict[str, dict[str, Any]] = {}
    for fund in book.get("funds", []):
        quarters = fund.get("quarters") or []
        if not quarters:
            continue
        latest = quarters[0]["holdings"].get(symbol)
        previous = quarters[1]["holdings"].get(symbol) if len(quarters) > 1 else None
        if latest and latest.get("shares", 0) > 0:
            change = None
            action = "held"
            if previous and previous.get("shares"):
                change = latest["shares"] / previous["shares"] - 1
                action = "added" if change > 0.001 else "reduced" if change < -0.001 else "held"
            elif previous is None:
                action = "new"
            total = sum(row["value"] for row in quarters[0]["holdings"].values()) or 1.0
            holders.append(
                {
                    "fund_id": fund["id"],
                    "fund": fund["name"],
                    "report_date": quarters[0]["report_date"],
                    "filed": quarters[0]["filed"],
                    "shares": latest["shares"],
                    "value": latest["value"],
                    "share_of_fund": latest["value"] / total,
                    "action": action,
                    "change": change,
                }
            )
        elif previous and previous.get("shares", 0) > 0:
            past.append({"fund_id": fund["id"], "fund": fund["name"], "report_date": quarters[1]["report_date"]})
        for quarter in quarters:
            row = quarter["holdings"].get(symbol)
            if not row:
                continue
            point = history_map.setdefault(quarter["report_date"], {"report_date": quarter["report_date"], "funds": 0, "value": 0.0})
            point["funds"] += 1
            point["value"] += row["value"]
    holders.sort(key=lambda row: row["value"], reverse=True)
    history = [history_map[key] for key in sorted(history_map)]
    return {
        "symbol": symbol,
        "us_symbol": symbol,
        "funds_tracked": len(book.get("funds", [])),
        "known": bool(holders or past or history),
        "holders": holders,
        "past_holders": past,
        "history": history,
        "note": book.get("note") or _NOTE,
    }
