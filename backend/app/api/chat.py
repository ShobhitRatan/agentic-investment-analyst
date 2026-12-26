"""Question answering over stock, portfolio, fund, and market data."""

from __future__ import annotations

import asyncio
import re
from typing import Any, cast

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.chat.resolve import Resolved, Stock, StockFinder, find_fund
from app.chat.stock import answer_stock, holder_line, money, topics, wants_verdict
from app.config import Settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.data.thirteenf import fund_detail, overview, peek_book, ticker_holders
from app.models.predict import Forecaster
from app.portfolio.suggest import RULES

router = APIRouter(prefix="/api/chat", tags=["chat"])

_DISCLAIMER = "Answers come from saved data and can be incomplete or out of date. Not investment advice."
_FOLLOW_UP = re.compile(r"\b(it|its|they|their|them|(this|that|the) (stock|company))\b", re.IGNORECASE)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)
    market: MarketCode = MarketCode.US
    risk_profile: str = "moderate"


def _reply(
    lines: list[str], sources: list[dict[str, str]] | None = None, stocks: list[Stock] | None = None
) -> dict[str, object]:
    return {
        "answer": "\n".join(lines),
        "written_by": "data",
        "sources": sources or [],
        "stocks": [{"symbol": s.symbol, "name": s.name} for s in stocks or []],
        "disclaimer": _DISCLAIMER,
    }


async def _portfolio(body: ChatRequest, request: Request, profile: str) -> dict[str, Any]:
    from app.api.portfolio import get_portfolio

    return cast(
        dict[str, Any], await asyncio.to_thread(get_portfolio, body.market, request, profile, None, None)
    )


async def _stock_from_history(body: ChatRequest, finder: StockFinder) -> list[Stock]:
    """The stock most recently asked about, so "what about its debt?" works."""
    asked = [turn.get("text", "")[:500] for turn in body.history if turn.get("role") == "user"]
    for earlier in reversed(asked[-3:]):
        found = await finder.find(earlier)
        if found.stocks:
            return found.stocks
    return []


@router.post("")
async def ask(body: ChatRequest, request: Request) -> dict[str, object]:
    settings = cast(Settings, request.app.state.settings)
    service = cast(MarketDataService, request.app.state.market_service)
    question = body.question.strip()
    lowered = question.lower()
    book = peek_book(settings.data_dir)
    profile = body.risk_profile if body.risk_profile in RULES else "moderate"

    about_portfolio = "portfolio" in lowered or "suggested" in lowered
    about_popular = re.search(r"\bmost (funds|investors)\b|\bstocks do most\b", lowered) is not None
    about_market = "beat the market" in lowered or "backtest" in lowered

    fund, rest = find_fund(question, book)
    finder = StockFinder(body.market, settings.data_dir, service)
    found = Resolved([]) if about_popular else await finder.find(rest)
    stocks = found.stocks
    if not (stocks or fund or found.unmatched or about_portfolio or about_popular or about_market) and (
        _FOLLOW_UP.search(question) or topics(question) or wants_verdict(question)
    ):
        stocks = await _stock_from_history(body, finder)

    if about_portfolio:
        payload = await _portfolio(body, request, profile)
        holdings = payload["holdings"]
        weights = {row["symbol"]: float(row["weight"]) for row in holdings}
        lines = [f"### Suggested {profile} portfolio, {body.market.value}", ""]
        for stock in stocks:
            held = weights.get(stock.symbol)
            lines.append(
                f"- **{stock.name} ({stock.symbol}):** "
                + (f"in the portfolio at {held:.1%}." if held is not None else "not in this portfolio.")
            )
        lines.append(
            f"- {len(holdings)} stocks from {payload['ranked_from']} ranked, "
            f"{float(payload['cash']):.1%} in cash."
        )
        lines += [f"- {row['name']} ({row['symbol']}): {float(row['weight']):.1%}" for row in holdings]
        lines.append(
            "- Picked for a strong 12-month price trend, with a limit per sector; calmer stocks get more."
        )
        title = f"Suggested {profile} portfolio, {body.market.value}"
        return _reply(lines, [{"title": title, "source": f"ranking for {payload['as_of']}"}], stocks)

    if about_popular and book:
        summary = overview(book)
        lines = ["### Stocks held by the most funds", ""]
        lines += [
            f"- {row['name']} ({row['symbol']}): {row['funds']} of {len(summary['funds'])} funds"
            for row in summary["popular"][:10]
        ]
        reports = f"13F reports for {summary['report_date']}"
        return _reply(lines, [{"title": "Stocks held by the most funds", "source": reports}])

    if fund and book:
        if stocks:
            lines = [f"### {fund['name']}", ""]
            for stock in stocks:
                rows = ticker_holders(book, stock.symbol)["holders"]
                row = next((r for r in rows if r["fund_id"] == fund["id"]), None)
                lines.append(
                    f"- {stock.name} ({stock.symbol}): "
                    + (holder_line(row).split(": ", 1)[1] if row else "not in its latest 13F report")
                    + "."
                )
            report = f"13F report for {book.get('report_date')}"
            return _reply(lines, [{"title": fund["name"], "source": report}], stocks)
        detail = fund_detail(book, fund["id"])
        if detail:
            lines = [f"### Largest positions of {detail['name']}", ""]
            for row in detail["holdings"][:10]:
                label = f"{row['name']} ({row['symbol']})" if row["symbol"] else row["name"]
                lines.append(f"- {label}: {row['share']:.1%} of reported shares, {money(row['value'])}")
            report = f"13F report for {detail['report_date']}"
            return _reply(lines, [{"title": detail["name"], "source": report}])

    if stocks:
        forecaster = cast(Forecaster, request.app.state.forecaster)
        answers = await asyncio.gather(
            *(
                answer_stock(s, question, service=service, forecaster=forecaster, finder=finder, book=book)
                for s in stocks
            )
        )
        lines = []
        sources = []
        for stock, answer in zip(stocks, answers, strict=True):
            lines += [*answer.lines, ""]
            prefix = f"{stock.symbol}: " if len(stocks) > 1 else ""
            sources += [{**s, "title": prefix + s["title"]} for s in answer.sources]
        return _reply(lines[:-1], sources, stocks)

    if about_market:
        payload = await _portfolio(body, request, profile)
        series = {row["key"]: row for row in payload["backtest"]["series"]}
        port = series.get("portfolio", {}).get("unseen", {})
        bench = series.get("benchmark", {}).get("unseen", {})
        lines = [
            "### Did the suggested portfolio beat the market?",
            "",
            "- In the period not used to choose the method, the portfolio returned "
            f"{float(port.get('cagr') or 0):.1%} a year.",
            f"- The market index returned {float(bench.get('cagr') or 0):.1%} a year over the same period.",
            "- These are simulated results after trading costs, not real trades.",
        ]
        through = f"prices through {payload['as_of']}"
        return _reply(lines, [{"title": "Portfolio backtest", "source": through}])

    if found.unmatched:
        return _reply(
            [
                f"I could not match \u201c{found.unmatched}\u201d to a US or Indian stock. "
                "Try the full company name or its ticker, for example NVDA or RELIANCE.NS."
            ]
        )
    return _reply(
        [
            "Name a company or ticker and I can give its price, valuation, risk outlook, news "
            "and the funds that hold it. I can also answer about the suggested portfolio "
            "and about what a fund holds."
        ]
    )
