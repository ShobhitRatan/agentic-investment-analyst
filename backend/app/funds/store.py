"""Fund holdings by quarter, and which ticker each security code (CUSIP) belongs to."""

from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Any

from app.config import Settings
from app.db import Database
from app.funds.filers import FILERS

SCHEMA = """
CREATE TABLE IF NOT EXISTS fund_filings (
    cik TEXT NOT NULL, report_date TEXT NOT NULL, accession TEXT NOT NULL, filed TEXT NOT NULL,
    total_value DOUBLE PRECISION NOT NULL,     -- US dollars, shares only (no options or bonds)
    PRIMARY KEY (cik, report_date)
);
CREATE TABLE IF NOT EXISTS fund_holdings (
    cik TEXT NOT NULL, report_date TEXT NOT NULL, cusip TEXT NOT NULL,
    kind TEXT NOT NULL,                        -- shares | call | put | bond
    issuer TEXT NOT NULL, shares DOUBLE PRECISION NOT NULL, value DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (cik, report_date, cusip, kind)
);
CREATE INDEX IF NOT EXISTS fund_holdings_cusip ON fund_holdings (cusip);
CREATE TABLE IF NOT EXISTS securities (
    cusip TEXT PRIMARY KEY, ticker TEXT NOT NULL,   -- '' when it has no US ticker
    name TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS securities_ticker ON securities (ticker);
"""
ALMOST_ALL = 0.9
SMALL_CHANGE = 0.01  # share changes below this count as "kept"


class FundStore(Database):
    def __init__(self, settings: Settings) -> None:
        target = settings.paper_database_url or settings.database_url or settings.data_dir / "paper.sqlite"
        super().__init__(target, SCHEMA)

    # --- writes -------------------------------------------------------------------------------

    def has_filing(self, cik: str, report_date: str) -> bool:
        sql = "SELECT 1 AS x FROM fund_filings WHERE cik = ? AND report_date = ?"
        return bool(self.query(sql, cik, report_date))

    def save_filing(
        self, cik: str, report_date: str, accession: str, filed: str, holdings: list[dict[str, Any]]
    ) -> None:
        self.write(
            "INSERT INTO fund_holdings VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            [
                (cik, report_date, h["cusip"], h["kind"], h["issuer"], h["shares"], h["value"])
                for h in holdings
            ],
        )
        total = sum(h["value"] for h in holdings if h["kind"] == "shares")
        # Last, so a filing counts as saved only when all of its holdings are.
        self.execute(
            "INSERT INTO fund_filings VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            cik, report_date, accession, filed, total,
        )  # fmt: skip

    def unmatched_cusips(self) -> list[str]:
        """Codes without a ticker lookup yet, the largest positions first."""
        rows = self.query(
            "SELECT h.cusip AS cusip, MAX(h.value) AS v FROM fund_holdings h "
            "LEFT JOIN securities s ON s.cusip = h.cusip WHERE s.cusip IS NULL AND h.kind = 'shares' "
            "GROUP BY h.cusip ORDER BY v DESC"
        )
        return [r["cusip"] for r in rows]

    def issuer(self, cusip: str) -> str:
        rows = self.query("SELECT MAX(issuer) AS issuer FROM fund_holdings WHERE cusip = ?", cusip)
        return str(rows[0]["issuer"] or "") if rows else ""

    def save_tickers(self, found: list[tuple[str, str, str]]) -> None:
        self.write("INSERT INTO securities VALUES (?, ?, ?) ON CONFLICT DO NOTHING", found)

    # --- reads --------------------------------------------------------------------------------

    def quarters(self) -> dict[str, list[str]]:
        """cik -> its report dates, newest first."""
        out: dict[str, list[str]] = {}
        for r in self.query("SELECT cik, report_date FROM fund_filings ORDER BY report_date DESC"):
            out.setdefault(r["cik"], []).append(r["report_date"])
        return out

    def holders(self, ticker: str) -> dict[str, Any]:
        """Funds that report this stock in their newest filing, and funds that held it earlier."""
        rows = self.query(
            "SELECT h.cik AS cik, h.report_date AS report_date, SUM(h.shares) AS shares, "
            "SUM(h.value) AS value, MAX(f.total_value) AS total, MAX(f.filed) AS filed "
            "FROM fund_holdings h JOIN securities s ON s.cusip = h.cusip "
            "JOIN fund_filings f ON f.cik = h.cik AND f.report_date = h.report_date "
            "WHERE s.ticker = ? AND h.kind = 'shares' GROUP BY h.cik, h.report_date",
            ticker,
        )
        quarters = self.quarters()
        by_fund: dict[str, dict[str, dict[str, Any]]] = {}
        for r in rows:
            by_fund.setdefault(r["cik"], {})[r["report_date"]] = r
        split = split_factor(
            [(held[q[1]], held[q[0]]) for cik, held in by_fund.items()
             if len(q := quarters[cik]) > 1 and q[0] in held and q[1] in held]
        )  # fmt: skip
        current, past = [], []
        for cik, held in by_fund.items():
            newest = quarters[cik][0]
            name = FILERS.get(cik, cik)
            if newest not in held:
                last = held[max(held)]
                past.append({"fund": name, "last_held": last["report_date"], "value": last["value"]})
                continue
            now = held[newest]
            before = held.get(quarters[cik][1]) if len(quarters[cik]) > 1 else None
            change = now["shares"] / (before["shares"] * split) - 1 if before else None
            if len(quarters[cik]) < 2:
                action = "unknown"
            elif change is None:
                action = "new"
            else:
                action = "kept" if abs(change) < SMALL_CHANGE else "added" if change > 0 else "reduced"
            current.append({
                "fund_id": cik, "fund": name, "report_date": newest, "filed": now["filed"],
                "shares": now["shares"],
                "value": now["value"], "share_of_fund": now["value"] / now["total"] if now["total"] else 0.0,
                "action": action, "change": change,
            })  # fmt: skip
        current.sort(key=lambda h: -h["value"])
        past.sort(key=lambda h: (h["last_held"], h["value"]), reverse=True)
        known = bool(rows) or ticker not in self.unsure([ticker])
        filed = Counter(d for dates in quarters.values() for d in dates)
        history = [
            {"report_date": d, "funds": sum(d in held for held in by_fund.values())}
            for d in sorted(filed)
            if filed[d] >= ALMOST_ALL * len(quarters)  # not while a quarter's reports are still coming in
        ]
        return {
            "funds_tracked": len(quarters), "holders": current, "past_holders": past,
            "known": known, "history": history if rows else [],
        }  # fmt: skip

    def unsure(self, tickers: list[str]) -> set[str]:
        """Tickers without a security code while some codes are still to be looked up: funds may hold them."""
        marks = ", ".join("?" * len(tickers))
        rows = self.query(f"SELECT DISTINCT ticker FROM securities WHERE ticker IN ({marks})", *tickers)
        missing = set(tickers) - {r["ticker"] for r in rows}
        return missing if missing and self.unmatched_cusips() else set()

    def holder_counts(self, tickers: list[str]) -> dict[str, int]:
        """How many funds report each stock in their newest filing; leaves out stocks not looked up yet."""
        if not tickers:
            return {}
        marks = ", ".join("?" * len(tickers))
        rows = self.query(
            "SELECT s.ticker AS ticker, COUNT(DISTINCT h.cik) AS n FROM fund_holdings h "
            "JOIN securities s ON s.cusip = h.cusip "
            "JOIN (SELECT cik, MAX(report_date) AS newest FROM fund_filings GROUP BY cik) q "
            "ON q.cik = h.cik AND q.newest = h.report_date "
            f"WHERE h.kind = 'shares' AND s.ticker IN ({marks}) "
            "GROUP BY s.ticker",
            *tickers,
        )
        found = {r["ticker"]: int(r["n"]) for r in rows}
        unsure = self.unsure(tickers)
        return {t: found.get(t, 0) for t in tickers if t not in unsure}

    def most_held(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.query(
            "SELECT s.ticker AS ticker, MAX(s.name) AS name, COUNT(DISTINCT h.cik) AS funds, "
            "SUM(h.value) AS value FROM fund_holdings h JOIN securities s ON s.cusip = h.cusip "
            "JOIN (SELECT cik, MAX(report_date) AS newest FROM fund_filings GROUP BY cik) q "
            "ON q.cik = h.cik AND q.newest = h.report_date WHERE h.kind = 'shares' AND s.ticker != '' "
            "GROUP BY s.ticker ORDER BY funds DESC, value DESC LIMIT ?",
            limit,
        )

    def top_holdings(self, cik: str, limit: int = 10) -> dict[str, Any] | None:
        """A fund's largest positions in its newest filing."""
        filing = self.query("SELECT * FROM fund_filings WHERE cik = ? ORDER BY report_date DESC LIMIT 1", cik)
        if not filing:
            return None
        f = filing[0]
        rows = self.query(
            "SELECT h.issuer AS issuer, COALESCE(s.ticker, '') AS ticker, h.value AS value "
            "FROM fund_holdings h LEFT JOIN securities s ON s.cusip = h.cusip "
            "WHERE h.cik = ? AND h.report_date = ? AND h.kind = 'shares' ORDER BY h.value DESC LIMIT ?",
            cik, f["report_date"], limit,
        )  # fmt: skip
        return {
            "fund": FILERS.get(cik, cik),
            "report_date": f["report_date"],
            "filed": f["filed"],
            "total_value": f["total_value"],
            "holdings": [r | {"share_of_fund": r["value"] / f["total_value"]} for r in rows],
        }


def split_factor(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> float:
    """New shares per old share if the stock split between the two reports, else 1.

    A split shows up as most funds' share counts growing by the same whole number while the price
    falls by it. Without this, every holder of a split stock would look like a big buyer.
    """
    usable = [(a, b) for a, b in pairs if a["shares"] > 0 and b["shares"] > 0 and b["value"] > 0]
    if not usable:
        return 1.0
    grew = median(b["shares"] / a["shares"] for a, b in usable)
    fell = median((a["value"] / a["shares"]) / (b["value"] / b["shares"]) for a, b in usable)
    n = round(grew)
    return float(n) if n >= 2 and abs(grew / n - 1) < 0.15 and abs(fell / n - 1) < 0.3 else 1.0
