"""What a question is about: companies, funds and topics, found by fixed rules."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from app.data.markets import MarketCode
from app.data.universes import names_of
from app.funds.filers import FILERS

MAX_STOCKS, MAX_FUNDS = 3, 2
_LEGAL = re.compile(r" (inc|corp|corporation|company|co|ltd|limited|plc|the|llc|lp|nv|sa|class [a-c])$")
_GENERAL = re.compile(r" (group|holdings?|technologies|international|industries|india)$")
# First words of company names that are also everyday words: they need the full name or a capital.
_EVERYDAY_WORDS = """
target gap block match ball best key progressive public waters ross news west general american national
first united global advanced applied digital southern northern western eastern international texas new
consolidated capital state principal host simon universal southwest air bank indian india tata power home
dollar electronic genuine mid world life great delta union camden check cooper fair live monster motor old
paramount regions steel super trade under focus five fund stock jack hero blue star can carrier crown
discover dover eaton edison energy entergy equity essential federal fortune franklin hub iron john lam
martin max mosaic pool republic snap viva zoom
"""
_EVERYDAY = set(_EVERYDAY_WORDS.split())
_NOT_TICKERS_WORDS = "A I US IN AI CEO CFO ETF IPO SEC GDP FAQ OK USA NSE BSE PPO AND OR THE WHO WHY HOW"
_NOT_TICKERS = set(_NOT_TICKERS_WORDS.split())
_GROUPS = {"tata", "adani", "bajaj", "mahindra", "birla", "jsw", "hdfc", "icici", "kotak", "godrej"}
# Names people use that are not the listed name.
ALIASES = {
    "google": "GOOGL",
    "facebook": "META",
    "instagram": "META",
    "zomato": "ETERNAL.NS",
    "sbi": "SBIN.NS",
    "l&t": "LT.NS",
}
# Fund names whose first word alone is too common to mean the fund.
_COMMON_FUND_WORDS = {"select", "east", "gates", "lone", "whale", "brown"}
T_ROWE = "0000080255"

# Words of a question that are not a name. A word missing here only costs one search without a result.
_COMMON_WORDS = """
13f a about above actually after again against aggressive ago ai all also although always am an analyse
analysis analyze and another answer answers any anything app are around as ask asked at average away back
bad be beat because been before being below best better between big biggest bot both bought bring bse
bubble but buy buying by can cap cash ceo cfo chart chatbot cheap check common companies company compare
compared conservative cool could crash current currently data date day days debt december details did
didnt different discuss dividend dividends do does doesnt doing done dont down drop during each earlier
earning earnings either else etf ever every expect expected expensive explain fall far fell few find fine
first followed following for forecast forecasts from fund fundamentals funds future gain gdp get give
given gives go going good got great group grow growth had happen happened has have having he headline
headlines hedge held hello help her here hey hi high higher highest him his history hold holder holders
holding holdings holds how hows i if im in index india indian industry info information instead into
invest invested investing investment investments investor investors invests ipo is isnt it its ive
january joke just keep kind know largest last late latest least less let like likely list listed long
longterm look looking lose loss lot low lower lowest made major make making many margin margins market
markets may maybe me mean means meant might moderate moment momentum money month months more most move
much must my name need new newest news next nice no not nothing now nse number numbers of off ok okay old
on once one only opinion or other others our out outlook over overall own owned owner owners owns past
pay pe people per perform performance performed performing person pick picked picks please popular
portfolio portfolios position positions possible ppo predict prediction previous price prices profit
projected projection put quarter quarters question rally rank ranked ranking rate rather ratio ratios
reason recent recently recommend recommended record report reported reports result results return returns
revenue right rise risen risk risky safe said same say score sec sector see sell selling sentiment shall
share shares she short should show signal since site six size small so sold some something soon stake
stakes start still stock stocks strong suggest suggested suggestion suggestions sure take talk target
technicals tell term than thank thanks that the their them then there these they thing things think this
those three through time to today together told tomorrow too top total track trade traded trading trend
true trust two under until up upcoming update us usa use valuation value versus very view volatile
volatility vs want was way we week weeks welcome well went were what whats when where wheres whether
which while who whom whos whose why will with within without wont work world worst worth worthwhile would
wrong year years yes yesterday yet you your youre
"""
_COMMON = set(_COMMON_WORDS.split())

TOPICS = {
    "portfolio": r"portfolio|pick(s|ed)?\b|suggest|recommend|conservative|moderate|aggressive"
    r"|should i (buy|own)",
    "backtest": r"beat|backtest|track record|perform|how (well|good)|market index|past results"
    r"|returns?\b|\bdone\b|doing",
    "popular": r"(most|popular|common|top|favou?rite).{0,30}(held|hold|own|fund|stock)|funds? (like|love)",
}  # fmt: skip


@dataclass
class Subject:
    stocks: list[str] = field(default_factory=list)  # symbols
    funds: list[str] = field(default_factory=list)  # filer numbers
    topics: set[str] = field(default_factory=set)
    names: dict[str, str] = field(default_factory=dict)  # of stocks found by searching
    # Symbols found by the first word of their name only: "rocket" -> Rocket Companies, or Rocket Lab?
    guesses: dict[str, str] = field(default_factory=dict)
    unknown: list[str] = field(default_factory=list)  # other names, as written; maybe stocks to search for

    def __bool__(self) -> bool:
        return bool(self.stocks or self.funds or self.topics)


def plain_words(text: str) -> str:
    """Lower case without punctuation: "J.B. Hunt" -> "jb hunt", "Moody's" -> "moodys"."""
    text = re.sub(r"\(.*?\)", " ", text.lower())
    text = re.sub(r"(?<=\b[a-z])\.(?=[a-z]\b)", "", text)  # initials
    text = re.sub(r"['\u2019]", "", text)
    return " ".join(re.sub(r"[^a-z0-9& ]+", " ", text).split()).strip("& ")


def _strip(name: str, *endings: re.Pattern[str]) -> str:
    while True:
        cut = name
        for ending in endings:
            cut = ending.sub("", cut).strip("& ")
        if cut == name or not cut:
            return name
        name = cut


def short_name(name: str) -> str:
    """'Micron Technology, Inc.' -> 'micron technology'."""
    return _strip(plain_words(name), _LEGAL, _GENERAL)


def company_names() -> dict[str, str]:
    return names_of(MarketCode.US) | names_of(MarketCode.IN)


def _full_names(name: str) -> set[str]:
    legal = _strip(plain_words(name), _LEGAL)
    return {legal, _strip(legal, _LEGAL, _GENERAL)}


@lru_cache(maxsize=1)
def _phrases() -> dict[str, list[str]]:
    """Words that name a company -> its symbols (two for companies with two share classes)."""
    names = company_names()
    out: dict[str, list[str]] = {}
    firsts: dict[str, list[str]] = {}
    # Class A shares first: they stand for the company when it has two classes
    for symbol, name in sorted(names.items(), key=lambda item: "(Class A)" not in item[1]):
        legal = _strip(plain_words(name), _LEGAL)
        for phrase in _full_names(name) - _GROUPS:
            out.setdefault(phrase, []).append(symbol)
        firsts.setdefault(legal.split()[0], []).append(symbol)
    for first, symbols in firsts.items():  # "micron" is enough when no other company starts with it
        if len(symbols) == 1 and len(first) >= 4 and first not in _GROUPS:
            out.setdefault(first, symbols)
    for alias, symbol in ALIASES.items():
        out[alias] = [symbol]
    return out


def _funds(text: str) -> list[str]:
    if " t rowe " in text:
        return [T_ROWE]
    found = []
    for cik, fund in FILERS.items():
        short = short_name(fund)
        first = short.split()[0]
        if f" {short} " in text or (first not in _COMMON_FUND_WORDS and f" {first} " in text):
            found.append(cik)
    return found


def _tickers(question: str, market: MarketCode, names: dict[str, str], used: set[str]) -> list[str]:
    """Tickers written in capitals, or with a $ in front."""
    out = []
    for token in re.findall(r"\$?\b[A-Z][A-Z0-9&]{0,11}(?:[.-][A-Z]{1,2})?\b", question):
        bare = token.lstrip("$")
        if token[0] != "$" and (len(bare) == 1 or bare in _NOT_TICKERS or bare.lower() in used):
            continue
        options = [bare, f"{bare}.NS"] if market is MarketCode.US else [f"{bare}.NS", bare]
        known = next((s for s in options if s in names), None)
        if known or token[0] == "$":
            out.append(known or bare)
    return out


def _unknown_names(question: str, known: set[str]) -> list[str]:
    """Runs of words that are neither everyday words nor part of a name already found."""
    out: list[str] = []
    run: list[str] = []
    for word in [*re.findall(r"[^\s,;:?!()\"]+", question), ""]:
        plain = plain_words(re.sub(r"['\u2019]s$", "", word)).replace("&", "")
        # "P/E" and "buy/sell" are several everyday words, not a name
        parts = [w for w in plain.split() if len(w) > 1 and not w.isdigit()]
        if any(w not in _COMMON and w not in known for w in parts):
            run.append(re.sub(r"['\u2019]s$", "", word).strip(".'$"))
        elif run:
            out.append(" ".join(run))
            run = []
    return out


def find_subject(question: str, market: MarketCode) -> Subject:
    # Once with "Micron's" as "micron", once with "Moody's" as "moodys".
    owner = re.sub(r"['\u2019]s\b", "", question)
    text = f" {plain_words(owner)} | {plain_words(question)} "
    capitals = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z]+", question[1:])}
    subject = Subject(topics={t for t, p in TOPICS.items() if re.search(p, text)})
    funds = _funds(text)
    fund_words = {short_name(FILERS[f]).split()[0] for f in funds}

    names = company_names()
    matched = [plain_words(FILERS[f]) for f in funds]  # "Baron Capital" is not Capital One
    by_name: list[str] = []
    phrases = [p for p in _phrases() if f" {p} " in text]
    for phrase in sorted(phrases, key=len, reverse=True):
        if phrase in fund_words or (phrase in _EVERYDAY and phrase not in capitals):
            continue
        # "Tata Motors" must not also find a company whose short name is part of it
        if any(f" {phrase} " in f" {m} " for m in matched):
            continue
        matched.append(phrase)
        # Two share classes, or a US and an Indian company of the same name: take the chosen market's.
        home = [s for s in _phrases()[phrase] if s.endswith(".NS") == (market is MarketCode.IN)]
        symbol = (home or _phrases()[phrase])[0]
        by_name.append(symbol)
        if phrase not in ALIASES and phrase not in _full_names(names.get(symbol, "")):
            subject.guesses[phrase] = symbol
    used = {w for m in matched if " " in m for w in m.split()} | fund_words
    tickers = _tickers(question, market, names, used)
    subject.stocks = list(dict.fromkeys(tickers + by_name))[:MAX_STOCKS]
    subject.funds = funds[:MAX_FUNDS]
    known = {w for m in matched if m not in subject.guesses for w in m.split()}
    known |= {t.removesuffix(".NS").lower() for t in tickers}
    names_left = _unknown_names(question, known)
    subject.unknown = [n for n in names_left if plain_words(n) not in subject.guesses]
    return subject
