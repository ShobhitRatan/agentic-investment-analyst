"""Look the facts for a question up in the database."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from app.agents.sentiment import to_label
from app.agents.store import RunStore
from app.chat.subject import Subject, company_names
from app.config import Settings
from app.data.markets import PROFILES, MarketCode
from app.data.service import MarketDataService
from app.funds.filers import FILERS
from app.funds.lookup import fund_holders
from app.funds.names import readable
from app.funds.store import FundStore
from app.models.predict import Forecaster
from app.paper.store import open_store
from app.portfolio.picker import STOCKS, saved_order, saved_picks, size

log = logging.getLogger(__name__)


@dataclass
class Fact:
    title: str
    source: str  # where it comes from, with its date
    lines: list[str]
    note: str = ""  # how to read the facts; shown once
    short: list[str] | None = None  # for an overview; None: all lines, []: leave it out


def money(value: float, symbol: str = "$") -> str:
    for size_, unit in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if abs(value) >= size_:
            return f"{symbol}{value / size_:.1f} {unit}"
    return f"{symbol}{value:,.0f}"


def day(value: str | date) -> str:
    d = date.fromisoformat(value) if isinstance(value, str) else value
    return f"{d:%b} {d.day}, {d.year}"


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def share(value: float) -> str:
    return "less than 0.1%" if value < 0.0005 else percent(value)


CURRENCY = {"USD": "$", "INR": "\u20b9"}


class Lookup:
    """Reads the saved data for one question."""

    def __init__(
        self,
        settings: Settings,
        runs: RunStore,
        market_data: MarketDataService,
        market: MarketCode,
        risk: str,
        forecaster: Forecaster | None = None,
    ) -> None:
        self.settings, self.runs, self.market_data = settings, runs, market_data
        self.market, self.risk, self.forecaster = market, risk, forecaster
        self.names = company_names()

    def label(self, symbol: str) -> str:
        name = self.names.get(symbol)
        return f"{name} ({symbol})" if name else symbol

    async def gather(self, subject: Subject, forecast: bool = False) -> list[Fact]:
        steps: list[Any] = []
        self.names = self.names | subject.names
        for symbol in subject.stocks:
            if forecast and self.forecaster is not None:
                steps.append(self.forecast(symbol))
            steps += [asyncio.to_thread(self.funds_holding, symbol, subject.funds), self.price(symbol),
                      asyncio.to_thread(self.pick_reason, symbol), asyncio.to_thread(self.report, symbol),
                      self.news(symbol), self.company(symbol)]  # fmt: skip
        if not subject.stocks:
            steps += [asyncio.to_thread(self.fund, cik) for cik in subject.funds]
        if "portfolio" in subject.topics and not subject.stocks:
            steps.append(asyncio.to_thread(self.portfolio))
        if "backtest" in subject.topics and not subject.stocks:
            steps.append(asyncio.to_thread(self.backtest))
        if "popular" in subject.topics and not subject.stocks and not subject.funds:
            steps.append(asyncio.to_thread(self.popular))
        facts: list[Fact] = []
        failed = 0
        for found in await asyncio.gather(*steps, return_exceptions=True):
            if isinstance(found, BaseException):  # one missing source must not lose the others
                log.warning("chat lookup failed: %s: %s", type(found).__name__, found)
                failed += 1
            elif found is not None:
                facts.append(found)
        if failed:
            facts.append(Fact("Missing", "this app", [f"{failed} of {len(steps)} lookups failed just now."]))
        return facts

    # --- one stock ----------------------------------------------------------------------------

    def funds_holding(self, symbol: str, asked: Sequence[str] = ()) -> Fact:
        r = fund_holders(self.settings, symbol)
        title = f"Funds holding {self.label(symbol)}"
        if r.us_symbol is None or not r.known:
            return Fact(title, "13F reports", [r.note])
        lines = [f"{len(r.holders)} of the {r.funds_tracked} followed US investors report holding it."]
        words = {"new": "new position", "kept": "little change", "unknown": "first report"}
        named = [FILERS[cik] for cik in asked]
        reported = {h.fund for h in r.holders}
        lines += [f"{f} does not report holding it in its newest report." for f in named if f not in reported]
        shown = [h for i, h in enumerate(r.holders) if i < 12 or h.fund in named]
        for h in shown:
            change = words.get(h.action) or f"{h.action} {percent(abs(h.change or 0))}"
            lines.append(
                f"{h.fund}: {money(h.value)}, {share(h.share_of_fund)} of its reported shares, {change}"
            )
        if len(r.holders) > len(shown):
            lines.append(f"and {len(r.holders) - len(shown)} more")
        if r.past_holders:
            sold = ", ".join(f"{p.fund} (last held {day(p.last_held)})" for p in r.past_holders[:8])
            lines.append(f"Held it in the last five quarters but not in their newest report: {sold}")
        newest = max((h.report_date for h in r.holders), default=None)
        source = f"13F reports{f' for the quarter ending {day(newest)}' if newest else ''}"
        return Fact(title, source, lines, r.note, short=lines[: 1 + len(named)])

    async def forecast(self, symbol: str) -> Fact:
        assert self.forecaster is not None
        f = await self.forecaster.forecast(symbol)
        lines = []
        if match := next(filter(None, (re.match(r"Only (\d+) trading", w) for w in f.warnings)), None):
            lines.append(f"Only {match[1]} trading days of prices exist, so treat this as very uncertain.")
        for band in f.growth:
            lines.append(
                f"{band.horizon_days // 21} month{'s' if band.horizon_days > 21 else ''}: middle estimate "
                f"{percent(band.p50)}, 8 in 10 outcomes between {percent(band.p10)} and {percent(band.p90)}"
            )
        if not lines:
            lines.append("There is not enough price history for a forecast.")
        note = "The forecast is a range from past price moves, not a promise. It does not know future news."
        return Fact(
            f"Forecast for {self.label(symbol)}", f"model run on prices to {day(f.as_of.date())}", lines, note
        )

    async def price(self, symbol: str) -> Fact:
        history = await self.market_data.get_history(symbol, "2y", "1d")
        close = history.series.frame["close"]
        cur = history.ticker.profile.currency_symbol
        last = pd.Timestamp(close.index[-1])
        lines = [f"Last close {cur}{close.iloc[-1]:,.2f}"]
        for label, sessions in (("1 month", 21), ("3 months", 63), ("12 months", 252)):
            if len(close) > sessions:
                lines.append(
                    f"Change over {label}: {percent(close.iloc[-1] / close.iloc[-1 - sessions] - 1)}"
                )
        return Fact(f"Price of {self.label(symbol)}", f"prices for {day(last.date())}", lines)

    def pick_reason(self, symbol: str) -> Fact | None:
        ranking = self._ranking(MarketCode.IN if symbol.endswith(".NS") else MarketCode.US)
        if ranking is None:
            return None
        title = f"{self.label(symbol)} in the suggested portfolios"
        source = f"ranking for {day(ranking['as_of'])}"
        everyone = [c["symbol"] for c in ranking["candidates"]]
        order = everyone[: ranking.get("ruled", len(everyone))]
        learned = ranking.get("agent", {})
        if symbol not in company_names():
            line = "Not suggested: the portfolios only choose from large, long-listed index stocks."
            return Fact(title, source, [line])
        if symbol not in everyone:
            return Fact(title, source, [
                f"Not suggested: it is not among the {len(order)} strongest 12-month trends of the "
                f"{ranking['ranked_from']} stocks ranked."
            ])  # fmt: skip
        c = ranking["candidates"][everyone.index(symbol)]
        weights = {risk: self._weights(ranking, risk) for risk in STOCKS}
        held = [f"{risk} ({percent(w[symbol])})" for risk, w in weights.items() if symbol in w]
        lines = [
            (f"Ranked {order.index(symbol) + 1} of {ranking['ranked_from']} by" if symbol in order else "Its")
            + f" 12-month price trend ({percent(c['momentum'])}, leaving out the latest month).",
            f"Yearly volatility {percent(c['volatility'])}; calmer stocks get a bigger share.",
            f"Suggested in: {', '.join(held)}."
            if held
            else "In no suggested portfolio: a sector limit or higher ranked stocks filled the places.",
        ]
        if learned:
            lines.append(f"The learning agent chooses the {', '.join(learned)} portfolio.")
        return Fact(title, source, lines)

    def report(self, symbol: str) -> Fact | None:
        found = self.runs.latest_reports([symbol]).get(symbol)
        if found is None:
            return None
        r = found[2]
        lines = [f"Signal: {r['action']} for {r['horizon']}, {percent(r['confidence'])} confidence"]
        for key in ("volatility", "fundamental", "technical", "sentiment", "risk"):
            if r.get(key) and r[key].get("summary"):
                lines.append(r[key]["summary"])
        short = lines[:1]
        if written := self.runs.latest_summary(symbol):  # the better of the two models' texts
            text = f"{written[1]} (written {day(written[0])})"
            lines.insert(0, text)
            short = [text]
        return Fact(
            f"Latest analysis of {self.label(symbol)}",
            f"analysis for {day(r['as_of'])}",
            lines,
            short=short,
        )

    async def news(self, symbol: str) -> Fact:
        """Saved headlines with their scores; without any, the newest ones from Yahoo."""
        title = f"News on {self.label(symbol)}"
        rows = await asyncio.to_thread(self._saved_news, symbol)
        if rows:
            lines = [
                r["title"]
                + ("" if r["score"] is None else f" ({to_label(r['score'])}, score {r['score']:+.2f})")
                for r in rows
            ]
            newest = rows[0]["published_at"]
        else:
            items = [i for i in await self.market_data.get_news(symbol) or [] if i.title][:5]
            if not items:
                return Fact(title, "headlines", ["No headlines were found for this stock."], short=[])
            lines = [f"{i.title} ({i.publisher})" if i.publisher else i.title for i in items]
            newest = max((str(i.published_at) for i in items if i.published_at), default=None)
        source = f"headlines up to {day(newest[:10])}" if newest else "headlines"
        return Fact(title, source, lines, short=lines[:2])

    def _saved_news(self, symbol: str) -> list[dict[str, Any]]:
        store = open_store(self.settings)
        try:
            return store.query(
                "SELECT title, published_at, score FROM headlines WHERE symbol = ? "
                "ORDER BY published_at DESC NULLS LAST LIMIT 5",
                symbol,
            )
        finally:
            store.close()

    async def company(self, symbol: str) -> Fact | None:
        f = await self.market_data.get_fundamentals(symbol)
        if f is None:
            return None
        cur = CURRENCY.get(f.currency or "", f"{f.currency} " if f.currency else "")
        shown: list[tuple[str, Any, Callable[[Any], str]]] = [
            ("Market value", f.market_cap, lambda v: money(v, cur)),
            ("Price to earnings", f.trailing_pe, lambda v: f"{v:.1f}"),
            ("Price to expected earnings", f.forward_pe, lambda v: f"{v:.1f}"),
            ("Profit margin", f.profit_margin, percent),
            ("Revenue growth over a year", f.revenue_growth, percent),
            ("Earnings growth over a year", f.earnings_growth, percent),
            ("Debt compared with equity", f.debt_to_equity, lambda v: f"{v:.2f}"),
            ("Dividend yield", f.dividend_yield, percent),
            ("Next earnings report", f.next_earnings_date, day),
        ]
        lines = [f"{name}: {show(v)}" for name, v, show in shown if v is not None]
        if f.sector:
            lines.insert(0, f"Sector: {' / '.join(filter(None, [f.sector, f.industry]))}")
        if not lines:
            return None
        short = [x for x in lines if x.startswith(("Market value", "Price to earnings", "Revenue", "Next"))]
        return Fact(
            f"Company numbers of {self.label(symbol)}", "Yahoo Finance, newest figures", lines, short=short
        )

    # --- funds and portfolios -----------------------------------------------------------------

    def fund(self, cik: str) -> Fact | None:
        store = FundStore(self.settings)
        try:
            f = store.top_holdings(cik)
        finally:
            store.close()
        if f is None:
            return None
        lines = [f"Reported US shares worth {money(f['total_value'])}. Largest positions:"]
        lines += [
            f"{readable(self.names.get(h['ticker']) or h['issuer'])}{ticker}: {percent(h['share_of_fund'])}"
            for h in f["holdings"]
            for ticker in (f" ({h['ticker']})" if h["ticker"] else "",)
        ]
        return Fact(
            f"Holdings of {f['fund']}", f"13F report for the quarter ending {day(f['report_date'])}", lines
        )

    def popular(self) -> Fact | None:
        store = FundStore(self.settings)
        try:
            rows, tracked = store.most_held(), len(store.quarters())
        finally:
            store.close()
        if not rows:
            return None
        lines = [
            f"{readable(self.names.get(r['ticker']) or r['name'])} ({r['ticker']}): "
            f"held by {r['funds']} of {tracked} funds"
            for r in rows
        ]
        return Fact("Stocks held by the most funds", "newest 13F report of each fund", lines)

    def portfolio(self) -> Fact | None:
        ranking = self._ranking(self.market)
        if ranking is None:
            return None
        w = self._weights(ranking, self.risk)
        lines = [
            f"{len(w)} stocks from {ranking['ranked_from']} ranked, {percent(1 - sum(w.values()))} in cash."
        ]
        lines += [f"{self.label(s)}: {percent(x)}" for s, x in w.items()]
        lines.append(
            "Picked by the learning agent, which adjusts how much each price signal counts as markets "
            "change, with a limit per sector; calmer stocks get more."
            if self.risk in ranking.get("agent", {})
            else "Picked for a strong 12-month price trend, with a limit per sector; calmer stocks get more."
        )
        market = "India" if self.market is MarketCode.IN else "US"
        return Fact(
            f"Suggested {self.risk} portfolio, {market}", f"ranking for {day(ranking['as_of'])}", lines
        )

    def backtest(self) -> Fact | None:
        store = open_store(self.settings)
        try:
            t = store.portfolio_test(self.market.value)
        finally:
            store.close()
        if t is None:
            return None
        labels = {self.risk: f"The {self.risk} portfolio", "equal_weight": "Every stock equally",
                  "index": "The market index"}  # fmt: skip
        lines = [
            f"{label}: {percent(r['cagr'])} a year, worst drop {percent(r['max_drawdown'])}"
            for k, label in labels.items()
            for r in (t["unseen"][k],)
        ]
        lines.append(
            "Simulated on past prices, not real trades. It uses companies in the index today, so it leaves "
            "out ones that failed and looks better than an investor would have done. The index leaves out "
            "dividends."
        )
        return Fact(
            f"Past results, {PROFILES[self.market].name}",
            f"backtest {day(t['split'])} to {day(t['end'])}",
            lines,
        )

    # --- helpers ------------------------------------------------------------------------------

    def _ranking(self, market: MarketCode) -> dict[str, Any] | None:
        store = open_store(self.settings)
        try:
            return store.latest_ranking(market.value)
        finally:
            store.close()

    @staticmethod
    def _weights(ranking: dict[str, Any], risk: str) -> dict[str, float]:
        candidates = ranking["candidates"]
        chosen, (_, invested) = saved_picks(ranking, risk), saved_order(ranking, risk)
        returns = pd.DataFrame({c["symbol"]: c["returns"] for c in candidates if c["symbol"] in chosen})
        weights = size(returns, chosen, risk).stocks.sort_values(ascending=False) * invested
        return {str(s): float(w) for s, w in weights.items()}
