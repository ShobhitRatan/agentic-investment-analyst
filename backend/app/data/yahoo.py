"""Yahoo Finance provider (yfinance). Free; used for the proof of concept in both markets.

This is the only module allowed to import yfinance.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import yfinance as yf
from tenacity import (
    RetryError,
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.data.provider import DataNotFoundError, ProviderUnavailableError
from app.schemas.company import CompanyFacts
from app.schemas.fundamentals import Fundamentals, NewsItem, SearchResult
from app.schemas.market import Interval, Period

log = logging.getLogger(__name__)

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


class YahooProvider:
    name = "yahoo"

    def __init__(self, max_concurrency: int = 4, max_retries: int = 4) -> None:
        # yfinance is synchronous and rate-limited: cap concurrent calls across threads.
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._max_retries = max_retries

    def _retrying(self, fn: Any) -> Any:
        return retry(
            reraise=False,
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential_jitter(initial=1, max=20),
            retry=retry_if_not_exception_type(DataNotFoundError),
        )(fn)

    def get_history(self, symbol: str, period: Period, interval: Interval) -> pd.DataFrame:
        try:
            frame: pd.DataFrame = self._retrying(self._fetch_once)(symbol, period, interval)
            return frame
        except RetryError as exc:
            raise ProviderUnavailableError(
                f"Yahoo Finance failed for {symbol} after {self._max_retries} attempts: "
                f"{exc.last_attempt.exception()}"
            ) from exc

    def _fetch_once(self, symbol: str, period: Period, interval: Interval) -> pd.DataFrame:
        with self._slots:
            df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True, actions=False)
        if df is None or df.empty:
            raise DataNotFoundError(f"No price data for {symbol} from Yahoo Finance")
        missing = [c for c in OHLCV if c not in df.columns]
        if missing:
            raise ProviderUnavailableError(f"Yahoo response for {symbol} lacks columns {missing}")
        log.info("yahoo: fetched %s rows for %s (%s, %s)", len(df), symbol, period, interval)
        out: pd.DataFrame = df[OHLCV]
        return out

    # --- fundamentals and news ----------------------------------------------------------------

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        try:
            result: Fundamentals = self._retrying(self._fundamentals_once)(symbol)
            return result
        except RetryError as exc:
            raise ProviderUnavailableError(
                f"Yahoo fundamentals failed for {symbol} after {self._max_retries} attempts: "
                f"{exc.last_attempt.exception()}"
            ) from exc

    def _fundamentals_once(self, symbol: str) -> Fundamentals:
        try:
            with self._slots:
                t = yf.Ticker(symbol)
                info: dict[str, Any] = t.info or {}
                try:
                    calendar = t.calendar or {}
                except Exception:  # calendar is optional; missing for indices and ETFs
                    calendar = {}
        except Exception as exc:
            raise ProviderUnavailableError(f"Yahoo fundamentals failed for {symbol}: {exc}") from exc
        if not info or info.get("quoteType") is None:
            raise DataNotFoundError(f"No fundamentals for {symbol} from Yahoo Finance")
        return fundamentals_from_info(symbol, info, calendar)

    def get_company_facts(self, symbol: str) -> CompanyFacts:
        try:
            facts: CompanyFacts = self._retrying(self._company_once)(symbol)
            return facts
        except RetryError as exc:
            raise ProviderUnavailableError(
                f"Yahoo company profile failed for {symbol}: {exc.last_attempt.exception()}"
            ) from exc

    def _company_once(self, symbol: str) -> CompanyFacts:
        try:
            with self._slots:
                info: dict[str, Any] = yf.Ticker(symbol).info or {}
        except Exception as exc:
            raise ProviderUnavailableError(f"Yahoo company profile failed for {symbol}: {exc}") from exc
        if info.get("quoteType") is None:
            raise DataNotFoundError(f"No company profile for {symbol} from Yahoo Finance")
        return company_facts_from_info(symbol, info)

    def get_news(self, symbol: str, limit: int) -> list[NewsItem]:
        try:
            items: list[NewsItem] = self._retrying(self._news_once)(symbol, limit)
            return items
        except RetryError as exc:
            raise ProviderUnavailableError(
                f"Yahoo news failed for {symbol} after {self._max_retries} attempts: "
                f"{exc.last_attempt.exception()}"
            ) from exc

    def _news_once(self, symbol: str, limit: int) -> list[NewsItem]:
        try:
            with self._slots:
                raw = yf.Ticker(symbol).get_news(count=limit) or []
        except Exception as exc:
            raise ProviderUnavailableError(f"Yahoo news failed for {symbol}: {exc}") from exc
        items = [item for item in (news_item(r) for r in raw) if item is not None]
        items.sort(key=lambda n: n.published_at or datetime.min, reverse=True)
        return items[:limit]

    def search(self, query: str, limit: int) -> list[SearchResult]:
        try:
            with self._slots:
                quotes = yf.Search(query, max_results=max(limit * 2, 10), news_count=0, lists_count=0).quotes
        except Exception as exc:
            raise ProviderUnavailableError(f"Yahoo search failed for {query!r}: {exc}") from exc
        out = [r for r in (search_result(q) for q in quotes or []) if r is not None]
        return out[:limit]


# Yahoo exchange codes we support: US listings and the two Indian exchanges. Futures, crypto and
# foreign listings (London GDRs, German quotes of Indian stocks, ...) are dropped.
US_EXCHANGES = {
    "NMS": "NASDAQ",
    "NGM": "NASDAQ",
    "NCM": "NASDAQ",
    "NAS": "NASDAQ",
    "NYQ": "NYSE",
    "NYS": "NYSE",
    "ASE": "NYSE American",
    "PCX": "NYSE Arca",
    "BTS": "Cboe BZX",
}
IN_EXCHANGES = {"NSI": "NSE", "BSE": "BSE", "BOM": "BSE"}
SEARCH_TYPES = {"EQUITY", "ETF", "INDEX"}


def search_result(q: dict[str, Any]) -> SearchResult | None:
    symbol = str(q.get("symbol") or "").upper()
    quote_type = str(q.get("quoteType") or "").upper()
    exchange = str(q.get("exchange") or "").upper()
    name = q.get("longname") or q.get("shortname") or symbol
    if not symbol or quote_type not in SEARCH_TYPES:
        return None
    if exchange in IN_EXCHANGES or symbol.endswith((".NS", ".BO")):
        if not symbol.endswith((".NS", ".BO")):
            return None
        market, exch = "IN", "NSE" if symbol.endswith(".NS") else "BSE"
    elif exchange in US_EXCHANGES and "." not in symbol and "=" not in symbol:
        market, exch = "US", US_EXCHANGES[exchange]
    elif quote_type == "INDEX" and symbol.startswith("^"):
        market, exch = (
            ("IN", "Index") if symbol in {"^NSEI", "^BSESN", "^NSEBANK", "^INDIAVIX"} else ("US", "Index")
        )
    else:
        return None
    return SearchResult(
        symbol=symbol, name=str(name).strip(), exchange=exch, market=market, quote_type=quote_type
    )


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _pct(value: Any) -> float | None:
    """Yahoo reports debtToEquity and dividendYield in percent (84.3 = 0.843)."""
    f = _num(value)
    return None if f is None else f / 100


def fundamentals_from_info(symbol: str, info: dict[str, Any], calendar: dict[str, Any]) -> Fundamentals:
    earnings = calendar.get("Earnings Date") if isinstance(calendar, dict) else None
    upcoming = [d for d in (earnings or []) if isinstance(d, date) and d >= date.today()]
    return Fundamentals(
        symbol=symbol,
        name=info.get("shortName") or info.get("longName"),
        quote_type=info.get("quoteType"),
        sector=info.get("sector"),
        industry=info.get("industry"),
        currency=info.get("currency"),
        market_cap=_num(info.get("marketCap")),
        trailing_pe=_num(info.get("trailingPE")),
        forward_pe=_num(info.get("forwardPE")),
        price_to_book=_num(info.get("priceToBook")),
        profit_margin=_num(info.get("profitMargins")),
        return_on_equity=_num(info.get("returnOnEquity")),
        debt_to_equity=_pct(info.get("debtToEquity")),
        revenue_growth=_num(info.get("revenueGrowth")),
        earnings_growth=_num(info.get("earningsGrowth")),
        free_cash_flow=_num(info.get("freeCashflow")),
        dividend_yield=_pct(info.get("dividendYield")),
        next_earnings_date=min(upcoming) if upcoming else None,
        source="yahoo",
    )


_DEGREES = re.compile(
    r",|\s+(?:Ph\.?\s?D|D\.V\.M|M\.D|J\.D|M\.?B\.?A|PGDM|[BM]\.\s?(?:Tech|E|Com|Sc|Pharm|A|S)|F?C\.?A)\b(?=\.|\s|,|$)"
)


def company_facts_from_info(symbol: str, info: dict[str, Any]) -> CompanyFacts:
    place = [info.get("city"), info.get("state"), info.get("country")]
    employees = _num(info.get("fullTimeEmployees"))
    website = str(info.get("website") or "")
    return CompanyFacts(
        symbol=symbol,
        name=info.get("longName") or info.get("shortName"),
        quote_type=info.get("quoteType"),
        description=info.get("longBusinessSummary") or None,
        sector=info.get("sector"),
        industry=info.get("industry"),
        headquarters=", ".join(str(part) for part in place if part) or None,
        website=website if website.startswith(("https://", "http://")) else None,
        employees=int(employees) if employees else None,
        chief_executive=_chief_executive(info.get("companyOfficers") or []),
        currency=info.get("financialCurrency") or info.get("currency"),
        revenue=_num(info.get("totalRevenue")),
        net_income=_num(info.get("netIncomeToCommon")),
        ebitda=_num(info.get("ebitda")),
        gross_margin=_num(info.get("grossMargins")),
        operating_margin=_num(info.get("operatingMargins")),
        total_cash=_num(info.get("totalCash")),
        total_debt=_num(info.get("totalDebt")),
        year_high=_num(info.get("fiftyTwoWeekHigh")),
        year_low=_num(info.get("fiftyTwoWeekLow")),
        source="yahoo",
    )


def _chief_executive(officers: list[dict[str, Any]]) -> str | None:
    """The group's chief executive. Indian companies often title the role managing director."""
    for pattern in (r"\bCEO\b|Chief Executive Officer", r"\bMD\b|Managing Director"):
        for officer in officers:
            title = str(officer.get("title") or "")
            divisional = re.search(r"\b(CEO|MD|Officer|Director) (of|for|-) ", title)
            if re.search(pattern, title) and not divisional and "former" not in title.lower():
                name = re.sub(r"^(Mr|Ms|Mrs|Dr|Prof|Shri|Sir)\.\s+", "", str(officer.get("name") or ""))
                # Drop trailing degrees: "Scott Smith Ph.D.", "Anup Bagchi B.Tech, PGDM"
                name = _DEGREES.split(name)[0]
                return " ".join(name.split()) or None
    return None


def news_item(raw: dict[str, Any]) -> NewsItem | None:
    """yfinance >= 0.2.5x nests the story under "content"; older versions are flat."""
    content = raw.get("content", raw)
    title = content.get("title")
    if not title:
        return None
    provider = content.get("provider") or {}
    url = (content.get("canonicalUrl") or {}).get("url") or content.get("link")
    published = content.get("pubDate") or content.get("providerPublishTime")
    when: datetime | None = None
    if isinstance(published, str):
        try:
            when = datetime.fromisoformat(published.replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            when = None
    elif isinstance(published, (int, float)):
        when = datetime.fromtimestamp(published, tz=UTC).replace(tzinfo=None)
    return NewsItem(
        title=str(title).strip(),
        publisher=provider.get("displayName") if isinstance(provider, dict) else content.get("publisher"),
        url=url,
        published_at=when,
        summary=content.get("summary") or None,
    )
