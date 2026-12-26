"""Work out which stocks and which fund a question names.

Local lists come first (SEC company titles, index members), then the provider's name search. Ordinary
words are never read as tickers: a ticker has to be written in capitals, with "$", with an exchange
suffix, or be an index member that is not a common word.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.data.universes import index_universe

log = logging.getLogger(__name__)

MAX_STOCKS = 3
_MAX_SEARCHES = 4
# SEC lists companies by size; one everyday word must match a company near the top of that list.
_SINGLE_WORD_RANK = 2000

_STOPWORDS = frozenset(  # fmt: skip
    """
a about above after again all also always am an and any anything app are around as at average back bad be
beat because been before being below best better between big both but by can cap capital cheap chart
close closing come company companies compare compared could current currently daily data day days debt
did difference dividend dividends do does doing done down drop dropped due during each earn earning
earnings easy else equity estimate estimates ever every expected expensive explain fall falling far
financial financials find first for forecast forecasts from fund funds fundamentals future general get
give go going good got great grow growing growth had happen happened happening has have he headline
headlines help high higher his hold holder holders holding holdings holds how i idea if in index india
indian info information institutional institutions into invest invested investing investment investor
investors is isn it its just know large largest last lately latest least less let like list listed long
look looking lose lot low lower make many margin margins market markets may me mean metrics might money
month months more most move moved moving much my name need new news next no not now number numbers of off
ok on one open opinion or other our out outlook over overvalued own owned owners owns pay pays pe people
per percent performance performed performing please portfolio position positions predict prediction
predictions price prices profit profitable profits projection quarter question range rate ratio ratios
read really recent recently recommend report reports research return returns revenue revenues right rise
rising risk risks risky rose safe sales say sector see sell selling sells shall share shares she short
should show since size so sold some start stock stocks strong suggested summary swing swings take target
tell term than thanks that the their them then there these they thing things think this those time to
today tomorrow top total trade traded trades trading trend trends under undervalued up us use valuation
value valued versus very volatile volatility vs want was way we week weeks weekly well were what when
where which while who whose why will with worth would year yearly years yesterday yet yield you your
buy buying bought buys analysis analyze analyse overview update updates view views details detail
stake stakes 13f filing filings file cash flow roe eps ceo etf usa usd inr nse bse
""".split()  # noqa: SIM905
)
_CAPS_NOT_TICKERS = {"AI", "CEO", "CFO", "EPS", "ETF", "FY", "GDP", "IPO", "IT", "OK", "PE", "PEG", "ROE"} | {
    "SEC", "TTM", "UK", "US", "USA", "USD", "INR", "NSE", "BSE", "YTD", "YOY", "EU", "FED", "ESG", "DCF",
}  # fmt: skip
# Everyday words that sit inside company names: General Motors, Capital One, State Bank of India.
_INSIDE_NAMES = {"of", "india", "indian", "general", "first", "capital", "one", "financial", "american"}
# Companies whose whole name is everyday words; matched only when written with capitals.
_EVERYDAY_NAMES = (
    (re.compile(r"(?<!^)\bTarget\b"), "TGT"),
    (re.compile(r"\bBest Buy\b"), "BBY"),
    (re.compile(r"\bcapital one\b", re.IGNORECASE), "COF"),
)
_ALIASES = {
    "google": "GOOGL",
    "facebook": "META",
    "coke": "KO",
    "jp morgan": "JPM",
    "tsmc": "TSM",
    "berkshire": "BRK-B",
    "p&g": "PG",
    "j&j": "JNJ",
}
_LEGAL = {
    "inc", "corp", "corporation", "ltd", "limited", "co", "company", "plc", "sa", "nv", "ag", "the",
    "holdings", "holding", "group", "de", "adr", "com", "lp", "llc", "class",
}  # fmt: skip
_BREAKS = {"and", "or", "vs", "versus", "than", "with", "to"}
_INDEX_NAMES = re.compile(r"\b(s&p(\s*500)?|nasdaq(\s*100)?|dow jones|nifty(\s*50)?|sensex)\b", re.IGNORECASE)
_SUFFIXED = re.compile(r"(?<![\w&.-])([A-Za-z0-9][A-Za-z0-9&-]{0,19}\.(?:NS|BO))\b", re.IGNORECASE)
_DOLLAR = re.compile(r"\$([A-Za-z]{1,5}(?:-[A-Za-z])?)\b")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9&-]*(?:'s\b)?")

_FUND_GENERIC = {
    "capital", "management", "group", "global", "corp", "partners", "associates", "investment",
    "investments", "asset", "advisory", "office", "family", "foundation", "trust", "equity", "fund",
}  # fmt: skip
_FUND_NEEDS_FULL_NAME = {"brown", "select", "durable"}


@dataclass(frozen=True)
class Stock:
    symbol: str
    name: str

    @property
    def is_india(self) -> bool:
        return self.symbol.endswith((".NS", ".BO"))


@dataclass
class Resolved:
    stocks: list[Stock]
    unmatched: str | None = None  # wording that looked like a company but matched nothing


@dataclass(frozen=True)
class _Directory:
    by_ticker: dict[str, str]
    titles: list[tuple[tuple[str, ...], str]]  # (name words, ticker), largest company first


def _name_words(name: str) -> tuple[str, ...]:
    words = [w.lower() for w in _WORD.findall(name.replace("'", "").replace("\u2019", "").replace(".", ""))]
    while len(words) > 1 and words[-1] in _LEGAL:
        words.pop()
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    return tuple(words)


@lru_cache(maxsize=4)
def _directory(path: str, _mtime: float) -> _Directory:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    by_ticker: dict[str, str] = {}
    titles: list[tuple[tuple[str, ...], str]] = []
    for row in payload.values():
        if not isinstance(row, dict):
            continue
        ticker, title = str(row.get("ticker") or "").upper(), str(row.get("title") or "").strip()
        if ticker and title:
            by_ticker.setdefault(ticker, title)
            titles.append((_name_words(title), ticker))
    return _Directory(by_ticker, titles)


def load_directory(data_dir: Path) -> _Directory:
    path = data_dir / "sec_company_tickers.json"
    try:
        return _directory(str(path), path.stat().st_mtime)
    except (OSError, ValueError) as exc:
        log.warning("SEC company list unavailable: %s", exc)
        return _Directory({}, [])


@lru_cache(maxsize=2)
def _members(market: MarketCode) -> frozenset[str]:
    return frozenset(index_universe(market))


def readable(name: str) -> str:
    name = re.sub(r"\s*/[A-Za-z]{2,3}/?$", "", name)  # SEC suffixes such as "/DE/" and "/NEW"
    if name != name.upper():
        return name
    return re.sub(r"\b(Inc|Corp|Ltd|Co)\b(?![./])", r"\1.", name.title())


class StockFinder:
    def __init__(self, market: MarketCode, data_dir: Path, service: MarketDataService) -> None:
        self.market = market
        self.directory = load_directory(data_dir)
        self.service = service
        self._searches = 0

    async def find(self, question: str) -> Resolved:
        found: list[Stock] = []
        for pattern in (_SUFFIXED, _DOLLAR):
            for match in pattern.finditer(question):
                symbol = match.group(1).upper()
                found.append(Stock(symbol, self._title(symbol)))
            question = pattern.sub(" , ", question)
        for pattern, symbol in _EVERYDAY_NAMES:
            if question != question.title() and pattern.search(question):
                found.append(Stock(symbol, self._title(symbol)))
                question = pattern.sub(" , ", question)
        question = _INDEX_NAMES.sub(" , ", question)
        shouting = question == question.upper()
        unmatched: str | None = None
        for run in _runs(question):
            stock = await self._match(run, shouting)
            if stock is not None:
                found.append(stock)
            elif unmatched is None and any(w[0].isupper() for w in run):
                unmatched = " ".join(run)
        unique = list({s.symbol: s for s in found}.values())
        return Resolved(unique[:MAX_STOCKS], None if unique else unmatched)

    async def us_listing(self, stock: Stock) -> Stock | None:
        """The US-listed line of an Indian company (Infosys, HDFC Bank, ...), if there is one."""
        wanted = _name_words(stock.name)
        for hit in await self._search(" ".join(wanted), MarketCode.US):
            if _name_words(hit.name) == wanted:
                return hit
        return None

    def _title(self, symbol: str) -> str:
        title = self.directory.by_ticker.get(symbol)
        return readable(title) if title else symbol

    async def _match(self, run: list[str], shouting: bool) -> Stock | None:
        spans = [run[i : i + n] for n in range(min(len(run), 4), 0, -1) for i in range(len(run) - n + 1)]
        for words in spans:
            # "McDonald's" is a name; "Apple's" is Apple. Try the word as written, then without the 's.
            for form in dict.fromkeys((tuple(words), (*words[:-1], words[-1].removesuffix("'s")))):
                stock = self._ticker(form[0], shouting) if len(form) == 1 else None
                stock = stock or self._by_name(list(form))
                if stock is not None:
                    return stock
            if len(words) == 1:
                words = [words[0].removesuffix("'s")]
            phrase = " ".join(words).lower()
            for hit in await self._search(phrase, None):
                target = _name_words(phrase)
                same_symbol = hit.symbol.split(".")[0].lower() == phrase
                name = _name_words(hit.name)
                joined = len(target) == 1 and len(phrase) >= 5 and name[0].startswith(phrase)  # ExxonMobil
                if same_symbol or joined or name[: len(target)] == target:
                    return hit
        return None

    def _ticker(self, word: str, shouting: bool) -> Stock | None:
        symbol = word.upper()
        if len(symbol) < 2 or symbol in _CAPS_NOT_TICKERS:
            return None
        written_as_ticker = word == symbol and not shouting
        india = f"{symbol}.NS"
        if self.market == MarketCode.IN and india in _members(MarketCode.IN):
            return Stock(india, symbol)
        if written_as_ticker and symbol in self.directory.by_ticker:
            return Stock(symbol, self._title(symbol))
        if len(symbol) >= 3 and symbol in _members(MarketCode.US):
            return Stock(symbol, self._title(symbol))
        if written_as_ticker and india in _members(MarketCode.IN):
            return Stock(india, symbol)
        return None

    def _by_name(self, words: list[str]) -> Stock | None:
        if self.market == MarketCode.IN:
            return None  # the SEC list would pick a US namesake; the name search knows both markets
        phrase = " ".join(words).lower()
        if phrase in _ALIASES:
            symbol = _ALIASES[phrase]
            return Stock(symbol, self._title(symbol))
        target = _name_words(phrase)
        if not target or len(phrase) < 3:
            return None
        prefix: str | None = None
        for rank, (title, ticker) in enumerate(self.directory.titles):
            if title == target:
                # An exact small-company name loses to a much larger company that starts the same way.
                return Stock(prefix or ticker, self._title(prefix or ticker))
            known = len(target) > 1 or rank < _SINGLE_WORD_RANK
            if prefix is None and known and title[: len(target)] == target:
                prefix = ticker
        return Stock(prefix, self._title(prefix)) if prefix else None

    async def _search(self, phrase: str, market: MarketCode | None) -> list[Stock]:
        if len(phrase) < 3 or self._searches >= _MAX_SEARCHES:
            return []
        self._searches += 1
        try:
            hits = await self.service.search(phrase, market) or []
        except Exception as exc:  # noqa: BLE001 - a failed search only means "no match"
            log.warning("stock search failed for %r: %s", phrase, exc)
            return []
        equities = [h for h in hits if h.quote_type == "EQUITY" or h.symbol.lower() == phrase]
        equities.sort(key=lambda h: h.market != self.market.value)  # stable: keeps relevance order
        return [Stock(h.symbol, readable(h.name)) for h in equities]


def _runs(question: str) -> list[list[str]]:
    """Neighbouring words that could be a company name, split at punctuation and ordinary words."""
    runs: list[list[str]] = []
    mixed_case = question != question.upper()
    text = re.sub(r"\bDr\.\s", "Dr ", question.replace("\u2019", "'"))
    for part in re.split(r"[,;:?!/()\"\u201c\u201d]|\.(?:\s|$)", text):
        current: list[str] = []
        for word in [*_WORD.findall(part), ""]:
            if word and not _is_ordinary(word, mixed_case):
                current.append(word)
                continue
            while current and current[0].lower() == "of":
                current.pop(0)
            while current and current[-1].lower() == "of":
                current.pop()
            if any(w.lower() not in _STOPWORDS or _typed_as_ticker(w, mixed_case) for w in current):
                runs.append(current)
            current = []
    return runs


def _typed_as_ticker(word: str, mixed_case: bool) -> bool:
    """NOW, ALL and LOW are tickers when typed in capitals inside a normal sentence."""
    return mixed_case and word.isupper() and len(word) >= 3 and word in _members(MarketCode.US)


def _is_ordinary(word: str, mixed_case: bool) -> bool:
    lowered = word.lower().removesuffix("'s")
    if lowered in _BREAKS or len(word) < 2 or word.isdigit():
        return True
    return lowered in _STOPWORDS and lowered not in _INSIDE_NAMES and not _typed_as_ticker(word, mixed_case)


def find_fund(question: str, book: dict[str, Any] | None) -> tuple[dict[str, Any] | None, str]:
    """(the 13F filer named in the question, the question without that name)."""
    for fund in (book or {}).get("funds", []):
        full = str(fund["name"])
        words = full.replace(",", "").split()
        while len(words) > 1 and words[-1].lower() in _FUND_GENERIC:
            words.pop()
        core = " ".join(words)
        names = [full] if core.lower() in _FUND_NEEDS_FULL_NAME else [full, core]
        for name in names:
            match = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.IGNORECASE)
            if match is None:
                continue
            # "Viking Therapeutics" and "Gates Industrial" are companies, not the funds.
            following = re.match(r"[\s-]+([A-Z][A-Za-z]+)", question[match.end() :])
            if following and following.group(1).lower() not in _FUND_GENERIC:
                continue
            return dict(fund), question[: match.start()] + " , " + question[match.end() :]
    return None, question
