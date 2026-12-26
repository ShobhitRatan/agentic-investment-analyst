"""Revenue by business line and region, and major customers, from the latest annual report's XBRL.

Only figures the company tagged itself are used. A split is shown only when its parts add up to total
revenue, so subtotals are never counted twice and overlapping categories are never mixed.
"""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from app.data.filings import _cik_for, _get_json, request_headers
from app.schemas.company import AnnualReport, MajorCustomer, RevenueSlice

log = logging.getLogger(__name__)

_FORMS = {"10-K", "20-F", "40-F"}
_CACHE_SECONDS = 3 * 24 * 60 * 60
# Indian companies that also file annual reports with the SEC: NSE symbol -> US ticker.
_US_FILER = {"INFY": "INFY", "WIPRO": "WIT", "HDFCBANK": "HDB", "ICICIBANK": "IBN", "DRREDDY": "RDY"}

_XBRLI = "{http://www.xbrl.org/2003/instance}"
_XBRLDI = "{http://xbrl.org/2006/xbrldi}"
_LINK = "{http://www.xbrl.org/2003/linkbase}"
_XLINK = "{http://www.w3.org/1999/xlink}"

_REVENUE = {
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "RevenuesNetOfInterestExpense",
    "SalesRevenueNet",
    "Revenue",
    "RevenueFromContractsWithCustomers",
}
_CONCENTRATION = {"ConcentrationRiskPercentage", "ConcentrationRiskPercentage1"}
_SEGMENT_AXES = {"StatementBusinessSegmentsAxis", "SegmentsAxis"}
_PRODUCT_AXES = {"ProductOrServiceAxis", "ProductsAndServicesAxis"}
_REGION_AXES = {"StatementGeographicalAxis", "GeographicalAreasAxis"}
_CONSOLIDATION_AXES = {"ConsolidationItemsAxis", "SegmentConsolidationItemsAxis"}
_CONCENTRATION_AXES = {
    "MajorCustomersAxis",
    "ConcentrationRiskByBenchmarkAxis",
    "ConcentrationRiskByTypeAxis",
}
_GENERIC_PRODUCTS = {"ProductMember", "ServiceMember", "ServiceOtherMember"}
_COUNTRIES = {
    "US": "United States", "CN": "China", "TW": "Taiwan", "JP": "Japan", "IN": "India", "SG": "Singapore",
    "HK": "Hong Kong", "KR": "South Korea", "GB": "United Kingdom", "DE": "Germany", "FR": "France",
    "CA": "Canada", "MX": "Mexico", "BR": "Brazil", "IE": "Ireland", "CH": "Switzerland", "NL": "Netherlands",
    "AU": "Australia", "IT": "Italy", "ES": "Spain", "IL": "Israel", "MY": "Malaysia", "VN": "Vietnam",
}  # fmt: skip
_MAX_PARTS = 16
_TOLERANCE = 0.00003  # rounding only
_UNALLOCATED = "UnallocatedMember"
_ANONYMOUS = re.compile(
    r"^((top|major|largest|significant|undisclosed|unnamed|single|other|one|two|three|four|five|ten)\s+)*"
    r"(customers?|clients?|distributors?|wholesale(r?s?)|resellers?|bottlers?|partners?)(/licensees?)?"
    r"(\s+\(?(\w|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\)?)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Fact:
    concept: str
    dims: dict[str, str]  # axis -> member, both without a namespace prefix
    start: str | None
    end: str
    value: float
    unit: str | None


def latest_annual_report(symbol: str, cache_dir: Path) -> AnnualReport | None:
    """None when the company files no annual report with the SEC, or it cannot be read."""
    base, _, suffix = symbol.partition(".")
    ticker = _US_FILER.get(base) if suffix else base
    if ticker is None or symbol.startswith("^"):
        return None
    path = cache_dir / "annual_reports" / f"{ticker}.json"
    try:
        if path.exists() and time.time() - path.stat().st_mtime < _CACHE_SECONDS:
            return AnnualReport.model_validate_json(path.read_text(encoding="utf-8"))
        report = _fetch(ticker, cache_dir)
        if report is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(report.model_dump_json(), encoding="utf-8")
        return report
    except Exception as exc:  # noqa: BLE001 - the page works without this section
        log.warning("annual report unavailable for %s: %s", symbol, exc)
        return None


def _fetch(ticker: str, cache_dir: Path) -> AnnualReport | None:
    cik = _cik_for(ticker, cache_dir)
    if cik is None:
        return None
    filings = _get_json(f"https://data.sec.gov/submissions/CIK{cik}.json").get("filings", {})
    found = _latest(filings.get("recent", {}))
    for older in [] if found else filings.get("files", [])[:2]:
        found = found or _latest(_get_json(f"https://data.sec.gov/submissions/{older['name']}"))
    if found is None:
        return None
    form, filed, accession = found
    folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
    names = [str(i["name"]) for i in _get_json(f"{folder}/index.json")["directory"]["item"]]
    instance = next((n for n in names if n.endswith("_htm.xml")), None)
    # Some filers put the labels inside the schema file instead of a separate label file.
    labels = next((n for n in names if n.endswith("_lab.xml")), None)
    labels = labels or next((n for n in names if n.endswith(".xsd")), None)
    if instance is None:
        return None
    return parse_report(
        _get_bytes(f"{folder}/{instance}"),
        _get_bytes(f"{folder}/{labels}") if labels else None,
        form=form,
        filed=date.fromisoformat(filed),
        url=f"{folder}/{accession}-index.html",
    )


def _latest(recent: dict[str, Any]) -> tuple[str, str, str] | None:
    rows = zip(
        recent.get("form", []), recent.get("filingDate", []), recent.get("accessionNumber", []), strict=False
    )
    return next(((str(f), str(d), str(a)) for f, d, a in rows if f in _FORMS), None)


def _get_bytes(url: str) -> bytes:
    response = httpx.get(url, headers=request_headers(), timeout=30)
    response.raise_for_status()
    return response.content


def parse_report(
    instance: bytes, labels: bytes | None, *, form: str, filed: date, url: str
) -> AnnualReport | None:
    root = ET.fromstring(instance)
    period_end = next((e.text for e in root if _local(e.tag) == "DocumentPeriodEndDate" and e.text), None)
    if period_end is None:
        return None
    facts = _facts(root)
    names = _labels(labels) if labels else {}
    year = [f for f in facts if f.end == period_end and _is_full_year(f)]
    revenue = [f for f in year if f.concept in _REVENUE and f.value > 0]
    totals = [f for f in revenue if not f.dims]
    top = max(totals, key=lambda f: f.value) if totals else None
    report = AnnualReport(
        form=form,
        filed=filed,
        period_end=date.fromisoformat(period_end),
        url=url,
        currency=top.unit if top else None,
        revenue=top.value if top else None,
        customers=_customers([f for f in facts if f.end == period_end], names),
    )
    if top is None:
        return report
    revenue = [f for f in revenue if f.unit == top.unit]
    # A company can tag net sales next to total revenue. A much smaller figure is only part of revenue.
    possible_totals = sorted(
        {f.value for f in totals if f.unit == top.unit and f.value >= 0.97 * top.value}, reverse=True
    )
    segments = _split(revenue, _SEGMENT_AXES, possible_totals)
    products = _split(revenue, _PRODUCT_AXES, possible_totals)
    specific = [member for member in products if member not in _GENERIC_PRODUCTS]
    if len(specific) >= 3 or not segments:
        lines, report.business_basis = products, "products"
    else:
        lines, report.business_basis = segments, "segments"
    if not lines:
        report.business_basis = None
    report.business_lines = _slices(lines, names)
    report.regions = _slices(_split(revenue, _REGION_AXES, possible_totals), names)
    return report


def _facts(root: ET.Element) -> list[_Fact]:
    contexts: dict[str, tuple[dict[str, str], str | None, str]] = {}
    for context in root.iter(f"{_XBRLI}context"):
        dims = {_bare(m.get("dimension")): _bare(m.text) for m in context.iter(f"{_XBRLDI}explicitMember")}
        dims |= {_bare(m.get("dimension")): "typed" for m in context.iter(f"{_XBRLDI}typedMember")}
        period = context.find(f"{_XBRLI}period")
        if period is None:
            continue
        end = period.findtext(f"{_XBRLI}endDate") or period.findtext(f"{_XBRLI}instant")
        if end:
            contexts[str(context.get("id"))] = (dims, period.findtext(f"{_XBRLI}startDate"), end.strip())
    units = {u.get("id"): _bare(u.findtext(f"{_XBRLI}measure")) for u in root.iter(f"{_XBRLI}unit")}
    out = []
    for element in root:
        concept = _local(element.tag)
        context_of = contexts.get(str(element.get("contextRef")))
        wanted = concept in _REVENUE or concept in _CONCENTRATION
        if not wanted or context_of is None or not element.text:
            continue
        try:
            value = float(element.text)
        except ValueError:
            continue
        dims, start, end = context_of
        out.append(_Fact(concept, dims, start, end, value, units.get(element.get("unitRef"))))
    return out


def _is_full_year(fact: _Fact) -> bool:
    if fact.start is None:
        return False
    return 340 <= (date.fromisoformat(fact.end) - date.fromisoformat(fact.start)).days <= 380


def _split(revenue: list[_Fact], axes: set[str], totals: list[float]) -> dict[str, float]:
    """member -> revenue for the most detailed set of members that adds up to a reported total."""
    by_concept: dict[str, dict[str, float]] = defaultdict(dict)
    for fact in revenue:
        dims = dict(fact.dims)
        for axis in _CONSOLIDATION_AXES & dims.keys():
            if dims[axis].startswith("OperatingSegments"):
                del dims[axis]
        if len(dims) == 1 and (axis := next(iter(dims))) in axes:
            by_concept[fact.concept].setdefault(dims[axis], fact.value)
    best: dict[str, float] = {}
    for parts in by_concept.values():
        for total in totals:
            chosen = _partition(parts, total)
            if len(chosen) > max(len(best), 1):
                best = chosen
    if best or axes != _SEGMENT_AXES:
        return best
    # Segments can leave a small unallocated part (corporate, other). Show it instead of hiding the split.
    for parts in by_concept.values():
        covered = sum(parts.values())
        if len(parts) >= 2 and 0.85 * totals[0] <= covered <= 1.005 * totals[0]:
            rest = totals[0] - covered
            return {**parts, _UNALLOCATED: rest} if rest > 0 else parts
    return {}


def _partition(parts: dict[str, float], total: float) -> dict[str, float]:
    """Detailed split if every left-out member is a subtotal of it; otherwise the top-level split.

    Without that check, a subtotal plus unrelated small members can reach the total by coincidence.
    """
    for skipped in (_GENERIC_PRODUCTS, {"ProductMember"}, set[str]()):
        kept = {k: v for k, v in parts.items() if k not in skipped}
        found = _adds_up(kept, total)
        if found:
            return found
    return {}


def _adds_up(parts: dict[str, float], total: float) -> dict[str, float]:
    items = sorted(parts.items(), key=lambda kv: kv[1], reverse=True)
    complete = len(items) <= _MAX_PARTS
    items = items[:_MAX_PARTS]
    allowed = total * _TOLERANCE
    sums = [0.0] * (1 << len(items))
    for mask in range(1, len(sums)):
        low = mask & -mask
        sums[mask] = sums[mask ^ low] + items[low.bit_length() - 1][1]
    matches = [m for m in range(1, len(sums)) if abs(sums[m] - total) <= allowed and m.bit_count() > 1]
    if not matches:
        return {}

    def explains_the_rest(mask: int) -> bool:
        within = [sums[m] for m in range(1, len(sums)) if m & ~mask == 0]
        rest = [v for i, (_, v) in enumerate(items) if not mask >> i & 1]
        return all(any(abs(v - s) <= allowed for s in within) for v in rest)

    detailed = sorted(matches, key=int.bit_count, reverse=True) if complete else []
    chosen = next((m for m in detailed if explains_the_rest(m)), None)
    if chosen is None:
        chosen = min(matches, key=lambda m: (m.bit_count(), abs(sums[m] - total)))
    return {k: v for i, (k, v) in enumerate(items) if chosen >> i & 1}


def _slices(parts: dict[str, float], names: dict[str, str]) -> list[RevenueSlice]:
    total = sum(parts.values())
    ordered = sorted(parts.items(), key=lambda kv: kv[1], reverse=True)
    return [RevenueSlice(name=_name(m, names), value=v, share=v / total) for m, v in ordered]


def _customers(facts: list[_Fact], names: dict[str, str]) -> list[MajorCustomer]:
    """Customers reported as a share of sales. Shares of unpaid invoices are a different measure."""
    ranges: dict[str, list[float]] = defaultdict(list)
    for fact in facts:
        if fact.concept not in _CONCENTRATION or "MajorCustomersAxis" not in fact.dims:
            continue
        benchmark = fact.dims.get("ConcentrationRiskByBenchmarkAxis", "")
        if "Revenue" not in benchmark and "Sales" not in benchmark:
            continue
        # Any other dimension means a share of one region or segment, not of the company.
        if fact.dims.keys() - _CONCENTRATION_AXES - {"RangeAxis"} or not 0 < fact.value <= 1:
            continue
        if fact.start is not None and not _is_full_year(fact):
            continue
        ranges[fact.dims["MajorCustomersAxis"]].append(fact.value)
    out = []
    for member, shares in ranges.items():
        name = _name(member, names)
        out.append(
            MajorCustomer(
                name=name,
                named=_ANONYMOUS.match(name) is None,
                share_low=min(shares),
                share_high=max(shares),
            )
        )
    return sorted(out, key=lambda c: c.share_high, reverse=True)


def _labels(xml: bytes) -> dict[str, str]:
    """member -> the wording printed in the report, or the full label when that is a code ("RMS")."""
    full: dict[str, str] = {}
    printed: dict[str, str] = {}
    root = ET.fromstring(xml)
    members: dict[str, str] = {}  # label resource id -> member
    located = {
        str(loc.get(f"{_XLINK}label")): str(loc.get(f"{_XLINK}href")).rsplit("#", 1)[-1].split("_", 1)[-1]
        for loc in root.iter(f"{_LINK}loc")
    }
    for arc in root.iter(f"{_LINK}labelArc"):
        members[str(arc.get(f"{_XLINK}to"))] = located.get(str(arc.get(f"{_XLINK}from")), "")
    for label in root.iter(f"{_LINK}label"):
        member = members.get(str(label.get(f"{_XLINK}label")), "")
        role, text = str(label.get(f"{_XLINK}role")).rsplit("/", 1)[-1], (label.text or "").strip()
        if member and text and role == "label":
            full[member] = text
        elif member and role == "terseLabel" and not text.isupper() and not text.lower().startswith("total"):
            printed[member] = text
    return full | {k: v for k, v in printed.items() if v}


def _name(member: str, names: dict[str, str]) -> str:
    if member == _UNALLOCATED:
        return "Other and unallocated"
    if member in _COUNTRIES:
        return _COUNTRIES[member]
    label = " ".join(names.get(member, "").split())
    label = label or re.sub(r"(?<=[a-z])(?=[A-Z])", " ", member.removesuffix("Member"))
    label = re.sub(r"\s*\[(member|domain)\]$", "", label, flags=re.IGNORECASE)
    label = re.sub(r"\s+segment$", "", label, flags=re.IGNORECASE)
    label = re.sub(r"\s+([\u00ae\u2122])", r"\1", label)
    if re.fullmatch(r"non[- ]?u\.?s\.?|outside (of )?the u\.?s\.?", label, re.IGNORECASE):
        return "Outside the United States"
    return label.title() if label.isupper() and len(label) > 4 else label


def _local(tag: Any) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _bare(name: str | None) -> str:
    return (name or "").strip().rsplit(":", 1)[-1]
