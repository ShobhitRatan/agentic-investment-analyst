"""What the followed funds hold and traded, taken together and one by one (the Funds page)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.data.markets import MarketCode
from app.data.universes import names_of
from app.funds.filers import FILERS
from app.funds.names import readable
from app.funds.store import SMALL_CHANGE, FundStore, split_factor

Position = dict[str, Any]  # shares, value, issuer


def _positions(store: FundStore, since: str) -> dict[tuple[str, str], dict[str, Position]]:
    """(fund, quarter) -> its shares by ticker."""
    out: dict[tuple[str, str], dict[str, Position]] = {}
    for r in store.query(
        "SELECT h.cik AS cik, h.report_date AS report_date, s.ticker AS ticker, MAX(s.name) AS name, "
        "SUM(h.shares) AS shares, SUM(h.value) AS value FROM fund_holdings h "
        "JOIN securities s ON s.cusip = h.cusip "
        "WHERE h.kind = 'shares' AND s.ticker != '' AND h.report_date >= ? "
        "GROUP BY h.cik, h.report_date, s.ticker",
        since,
    ):
        out.setdefault((r["cik"], r["report_date"]), {})[r["ticker"]] = r
    return out


def overview(store: FundStore, popular: int = 15, moves: int = 12) -> dict[str, Any]:
    """The most held stocks, and the ones most funds bought or sold in the newest quarter."""
    quarters = store.quarters()
    if not quarters:
        return {"funds": [], "popular": [], "moves": [], "report_date": None}
    since = min(q[min(1, len(q) - 1)] for q in quarters.values())
    positions = _positions(store, since)
    held: Counter[str] = Counter()
    value: Counter[str] = Counter()
    names: dict[str, str] = {}
    pairs: dict[str, list[tuple[Position | None, Position | None]]] = {}
    for cik, dates in quarters.items():
        now = positions.get((cik, dates[0]), {})
        for ticker, p in now.items():
            held[ticker] += 1
            value[ticker] += p["value"]
            names[ticker] = p["name"]
        if len(dates) > 1:
            before = positions.get((cik, dates[1]), {})
            for ticker in now.keys() | before.keys():
                pairs.setdefault(ticker, []).append((before.get(ticker), now.get(ticker)))
    traded = []
    for ticker, changes in pairs.items():
        if not held[ticker]:  # nobody has it any more: usually taken over, not sold
            continue
        split = split_factor([(a, b) for a, b in changes if a and b])
        bought = sold = 0
        for a, b in changes:
            change = (b["shares"] if b else 0) - (a["shares"] * split if a else 0)
            if a and b and abs(change) < SMALL_CHANGE * a["shares"] * split:
                continue
            bought += change > 0
            sold += change < 0
        traded.append((ticker, bought, sold))
    listed = names_of(MarketCode.US)

    def named(ticker: str) -> dict[str, str]:
        return {"symbol": ticker, "name": readable(listed.get(ticker) or names[ticker])}

    top = sorted(held, key=lambda t: (-held[t], -value[t]))[:popular]
    up = sorted(traded, key=lambda t: (t[2] - t[1], -t[1], -value[t[0]]))[: moves // 2]
    down = sorted(traded, key=lambda t: (t[1] - t[2], -t[2], -value[t[0]]))[: moves // 2]
    totals = {
        (r["cik"], r["report_date"]): r["total_value"] for r in store.query("SELECT * FROM fund_filings")
    }
    funds = [
        {"id": c, "name": FILERS.get(c, c), "value": totals[c, q[0]], "report_date": q[0]}
        for c, q in quarters.items()
    ]
    return {
        "report_date": max(q[0] for q in quarters.values()),
        "funds": sorted(funds, key=lambda f: str(f["name"]).lower()),
        "popular": [named(t) | {"funds": held[t], "value": value[t]} for t in top],
        "moves": [
            named(t) | {"bought": b, "sold": s}
            for t, b, s in dict.fromkeys(
                [m for m in up if m[1] > m[2]] + [m for m in down if m[2] > m[1]][::-1]
            )
        ],
    }


def fund_detail(store: FundStore, cik: str, limit: int = 15) -> dict[str, Any] | None:
    """One fund's largest positions against the quarter before, and its reported value by quarter."""
    filings = store.query("SELECT * FROM fund_filings WHERE cik = ? ORDER BY report_date", cik)
    if not filings:
        return None
    rows = store.query(
        "SELECT h.report_date AS report_date, h.cusip AS cusip, COALESCE(s.ticker, '') AS ticker, "
        "h.issuer AS issuer, h.value AS value FROM fund_holdings h "
        "LEFT JOIN securities s ON s.cusip = h.cusip "
        "WHERE h.cik = ? AND h.kind = 'shares' AND h.report_date >= ?",
        cik, filings[max(0, len(filings) - 2)]["report_date"],
    )  # fmt: skip
    newest = filings[-1]
    before = filings[-2] if len(filings) > 1 else None
    values: dict[str, Counter[str]] = {f["report_date"]: Counter() for f in filings}
    issuers: dict[str, tuple[str, str]] = {}
    for r in rows:
        key = r["ticker"] or r["cusip"]
        values[r["report_date"]][key] += r["value"]
        issuers[key] = (r["ticker"], r["issuer"])
    listed = names_of(MarketCode.US)

    def share(filing: dict[str, Any] | None, key: str) -> float | None:
        if filing is None or not filing["total_value"]:
            return None
        return float(values[filing["report_date"]][key] / filing["total_value"])

    counts = {
        r["report_date"]: int(r["n"])
        for r in store.query(
            "SELECT report_date, COUNT(*) AS n FROM fund_holdings WHERE cik = ? AND kind = 'shares' "
            "GROUP BY report_date",
            cik,
        )
    }
    top = values[newest["report_date"]].most_common(limit)
    return {
        "id": cik,
        "name": FILERS.get(cik, cik),
        "report_date": newest["report_date"],
        "filed": newest["filed"],
        "holdings": [
            {
                "symbol": issuers[key][0] or None,
                "name": readable(listed.get(issuers[key][0]) or issuers[key][1]),
                "value": value,
                "share": share(newest, key) or 0.0,
                "previous_share": share(before, key),
            }
            for key, value in top
        ],
        "history": [
            {
                "report_date": f["report_date"],
                "value": f["total_value"],
                "positions": counts.get(f["report_date"], 0),
            }
            for f in filings
        ],
    }
