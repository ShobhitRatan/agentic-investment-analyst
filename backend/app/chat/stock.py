"""Answer a question about one stock from the same data the company page shows."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.agents.relevance import split_headlines
from app.chat.resolve import Stock, StockFinder, readable
from app.data.markets import PROFILES, MarketCode
from app.data.service import HistoryResult, MarketDataService
from app.data.thirteenf import ticker_holders
from app.models.predict import Forecast, Forecaster
from app.schemas.fundamentals import Fundamentals, NewsItem

log = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 60
_TOPICS = {
    "funds": r"funds?|hold(s|ers?|ings?)?|own(s|ed|ers?)?|investors?|institution\w*|13f|stakes?",
    "news": r"news|headlines?|happen(ed|ing)?|latest|why",
    "numbers": (
        r"p/?e|valu(e|ed|ation)|(over|under)valued|expensive|cheap|cap|revenues?|sales|profit\w*|margins?|debt|"
        r"dividends?|yield|earnings|eps|grow(th|ing)?|roe|fundamentals?|financials?|ratios?|cash flow"
    ),
    "risk": (
        r"forecasts?|outlook|predict\w*|projections?|risk(s|y)?|safe|volatil\w*|swings?|future|"
        r"go(ing)? (up|down)|rise|fall|target"
    ),
    "price": r"price|trading|close[ds]?|chart|perform\w*|returns?|beat|up|down|drop\w*|fell|rose|worth",
}
_VERDICT = re.compile(
    r"\b(buy|sell|invest|recommend|worth it|good stock|should i|go(ing)? up|go(ing)? down)\b", re.IGNORECASE
)


@dataclass
class Answer:
    lines: list[str] = field(default_factory=list)
    sources: list[dict[str, str]] = field(default_factory=list)


def topics(question: str) -> set[str]:
    lowered = question.lower()
    return {name for name, words in _TOPICS.items() if re.search(rf"\b({words})\b", lowered)}


def wants_verdict(question: str) -> bool:
    return _VERDICT.search(question) is not None


def money(value: float, sign: str = "$") -> str:
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if abs(value) >= size:
            return f"{sign}{value / size:.1f} {word}"
    return f"{sign}{value:,.0f}"


async def answer_stock(
    stock: Stock,
    question: str,
    *,
    service: MarketDataService,
    forecaster: Forecaster,
    finder: StockFinder,
    book: dict[str, Any] | None,
) -> Answer:
    wanted = topics(question)
    if not wanted or wants_verdict(question):
        wanted = {"price", "numbers", "risk", "funds", "news"}
    market = MarketCode.IN if stock.is_india else MarketCode.US
    sign = PROFILES[market].currency_symbol

    # Company details also give the display name and the news filter, so they are always read.
    history, facts, news, forecast = await asyncio.gather(
        _safely(service.get_history(stock.symbol, "1y", "1d", market), "prices"),
        _safely(service.get_fundamentals(stock.symbol, market), "company numbers"),
        _safely(service.get_news(stock.symbol, market) if "news" in wanted else None, "news"),
        _safely(forecaster.forecast(stock.symbol, market) if "risk" in wanted else None, "forecast"),
    )
    name = stock.name
    if facts and facts.name and (facts.name != facts.name.upper() or name in stock.symbol):
        name = readable(facts.name)
    out = Answer([f"### {name} ({stock.symbol})", ""])
    if history is None and facts is None:
        out.lines.append(f"- Prices and company numbers for {stock.symbol} are not available right now.")
    _price(out, history, sign, detailed="price" in wanted)
    if "numbers" in wanted:
        _numbers(out, facts, sign)
    if "risk" in wanted:
        _risk(out, forecast)
    if "funds" in wanted:
        await _funds(out, stock, book, finder)
    if "news" in wanted:
        _news(out, stock, facts.name if facts and facts.name else stock.name, news)
    if wants_verdict(question):
        out.lines += [
            "",
            "I can't tell you whether to buy or sell: nothing in this app has proven skill at predicting "
            "price direction. For a fuller scored review, use Run agents on the company page.",
        ]
    return out


async def _safely(call: Any, what: str) -> Any:
    if call is None:
        return None
    try:
        return await asyncio.wait_for(call, _TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001 - one missing source must not lose the whole answer
        log.warning("chat: %s unavailable: %s", what, exc)
        return None


def _price(out: Answer, history: HistoryResult | None, sign: str, detailed: bool) -> None:
    if history is None or len(history.series.frame) < 2:
        return
    close = history.series.frame["close"].dropna()
    last, day = float(close.iloc[-1]), close.index[-1].date()
    move = last / float(close.iloc[-2]) - 1
    line = f"- **Price:** {sign}{last:,.2f} at the close on {day:%b %d, %Y} ({move:+.1%} on the day)"
    if detailed:
        line += (
            f". {last / float(close.iloc[0]) - 1:+.1%} since {close.index[0].date():%b %d, %Y}; "
            f"closes ranged from {sign}{float(close.min()):,.2f} to {sign}{float(close.max()):,.2f}"
        )
    out.lines.append(line + ".")
    out.sources.append({"title": "Prices", "source": f"{history.source}, {day.isoformat()}"})


def _numbers(out: Answer, facts: Fundamentals | None, sign: str) -> None:
    if facts is None:
        out.lines.append("- **Company numbers:** not available right now.")
        return
    size = [f"market value {money(facts.market_cap, sign)}"] if facts.market_cap else []
    if facts.trailing_pe is not None:
        size.append(f"price is {facts.trailing_pe:.1f} times the past year's earnings (P/E)")
    if facts.forward_pe is not None:
        size.append(f"{facts.forward_pe:.1f} times expected earnings")
    if facts.price_to_book is not None:
        size.append(f"price to book {facts.price_to_book:.1f}")
    business = [
        f"{label} {value:{spec}}"
        for label, value, spec in (
            ("revenue growth", facts.revenue_growth, "+.1%"),
            ("earnings growth", facts.earnings_growth, "+.1%"),
            ("profit margin", facts.profit_margin, ".1%"),
            ("return on equity", facts.return_on_equity, ".1%"),
            ("debt to equity", facts.debt_to_equity, ".2f"),
            ("dividend yield", facts.dividend_yield, ".2%"),
        )
        if value is not None
    ]
    if size:
        out.lines.append(f"- **Valuation:** {', '.join(size)}.")
    if business:
        out.lines.append(f"- **Business:** {', '.join(business)}.")
    if facts.next_earnings_date:
        out.lines.append(f"- **Next earnings:** {facts.next_earnings_date:%b %d, %Y}.")
    if size or business:
        out.sources.append({"title": "Company numbers", "source": facts.source or "provider"})
    else:
        out.lines.append("- **Company numbers:** none reported for this listing.")


def _risk(out: Answer, forecast: Forecast | None) -> None:
    if forecast is None:
        out.lines.append("- **Risk outlook:** not available right now.")
        return
    band = next((b for b in forecast.growth if b.label == "3M"), None)
    if band:
        out.lines.append(
            f"- **Possible range over 3 months:** {band.p10:+.0%} to {band.p90:+.0%}, "
            f"middle {band.p50:+.1%}. It is built to cover about four in five outcomes."
        )
    outlook = forecast.vol_outlook
    if outlook:
        word = "grow" if outlook.direction == "rise" else "ease"
        record = (
            f" At this confidence the model was right {outlook.historical_accuracy:.0%} of the time in tests."
            if outlook.historical_accuracy is not None
            else ""
        )
        chance = f"{outlook.confidence:.0%} chance they {word}."
        out.lines.append(f"- **Price swings next month:** {chance}{record}")
    if forecast.regime:
        out.lines.append(f"- **Volatility now:** {forecast.regime}.")
    out.sources.append({"title": "Risk outlook", "source": f"models as of {forecast.as_of.date()}"})


async def _funds(out: Answer, stock: Stock, book: dict[str, Any] | None, finder: StockFinder) -> None:
    if not book:
        out.lines.append("- **Funds:** the 13F reports are not loaded right now.")
        return
    listed, note = stock, ""
    if stock.is_india:
        us = await finder.us_listing(stock)
        if us is None:
            out.lines.append(
                "- **Funds:** 13F reports cover US-listed shares, so they do not show this Indian listing."
            )
            return
        listed, note = us, f" of the US-listed shares ({us.symbol})"
    data = ticker_holders(book, listed.symbol)
    holders = data["holders"]
    if not holders:
        out.lines.append(
            f"- **Funds:** none of the {data['funds_tracked']} followed US investors report a holding{note}."
        )
    else:
        out.lines.append(
            f"- **Funds:** {len(holders)} of the {data['funds_tracked']} followed US investors "
            f"report a holding{note}."
        )
        out.lines += [f"- {holder_line(row)}" for row in holders[:8]]
        if len(holders) > 8:
            out.lines.append(f"- And {len(holders) - 8} more on the company page.")
    when = holders[0]["report_date"] if holders else book.get("report_date")
    out.sources.append({"title": f"Funds holding {listed.symbol}", "source": f"13F reports for {when}"})


def holder_line(row: dict[str, Any]) -> str:
    change = row["change"]
    if row["action"] == "new":
        move = ", new position"
    elif change is None or row["action"] == "held":
        move = ", little change"
    else:
        move = f", {'bought more' if change > 0 else 'sold some'} ({change:+.0%})"
    part = "<0.1%" if row["share_of_fund"] < 0.001 else f"{row['share_of_fund']:.1%}"
    return f"{row['fund']}: {money(row['value'])}, {part} of its reported shares{move}"


def _news(out: Answer, stock: Stock, name: str, items: list[NewsItem] | None) -> None:
    kept, _ = split_headlines(stock.symbol, name, items or [])
    if not kept:
        out.lines.append("- **News:** no recent headlines name this company.")
        return
    out.lines.append("- **Recent headlines:**")
    for item in kept[:5]:
        when = f"{item.published_at:%b %d}" if item.published_at else None
        about = ", ".join(part for part in (item.publisher, when) if part)
        out.lines.append(f"- {item.title}" + (f" ({about})" if about else ""))
        source = {"title": item.title, "source": about or "news"}
        if item.url and item.url.startswith("https://"):
            source["url"] = item.url
        out.sources.append(source)
