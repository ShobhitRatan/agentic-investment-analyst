"""Build the index-wide stock lists used for PPO training and paper trading.

    python scripts/build_universe.py --market US     # S&P 500 (list from Wikipedia)
    python scripts/build_universe.py --market IN     # Nifty 500 (list from NSE Indices)

Writes app/data/universe/<market>.csv, one row per index member, with the reason if it is left out:
short history, thin trading, or a price jump that looks like a corporate action Yahoo did not
adjust for. Rerun once or twice a year. Members are today's, so past winners are over-represented.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import logging
from collections.abc import Callable
from html.parser import HTMLParser

import httpx
import pandas as pd

from app.config import Settings, get_settings
from app.data.markets import MarketCode
from app.data.service import MarketDataService
from app.data.universes import UNIVERSE_DIR

SOURCES = {
    MarketCode.US: "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    MarketCode.IN: "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv",
}
MIN_SESSIONS = 2000
MIN_DAILY_VALUE = {MarketCode.US: 20e6, MarketCode.IN: 100e6}  # median traded value, last year
# NSE price bands stop a stock opening more than 20% from the previous close, so a bigger gap is a
# data problem. US stocks can gap on news, so only extreme gaps are treated as errors there.
MAX_OPEN_GAP = {MarketCode.US: 0.6, MarketCode.IN: 0.21}
KNOWN_BAD = {"CONCOR.NS": "2025 bonus issue not adjusted"}  # inside the 20% band, found by hand


class _Table(HTMLParser):
    """Text of every cell of the table with id="constituents"."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.inside = self.cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.inside = dict(attrs).get("id") == "constituents"
        elif self.inside and tag == "tr":
            self.rows.append([])
        elif self.inside and tag == "td":
            self.cell = True
            self.rows[-1].append("")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self.inside = False
        elif tag == "td":
            self.cell = False

    def handle_data(self, data: str) -> None:
        if self.inside and self.cell:
            self.rows[-1][-1] += data


Member = tuple[str, str, str]  # symbol, sector, company name


def parse_us(text: str) -> list[Member]:
    table = _Table()
    table.feed(text)
    return [(r[0].strip().replace(".", "-"), r[2].strip(), r[1].strip()) for r in table.rows if len(r) > 3]


def parse_in(text: str) -> list[Member]:
    rows = csv.DictReader(io.StringIO(text))
    return [
        (f"{r['Symbol'].strip()}.NS", r["Industry"].strip(), r["Company Name"].strip())
        for r in rows
        if not r["Symbol"].startswith("DUMMY")
    ]


PARSERS: dict[MarketCode, Callable[[str], list[Member]]] = {
    MarketCode.US: parse_us,
    MarketCode.IN: parse_in,
}


def problem(frame: pd.DataFrame, market: MarketCode) -> str:
    """Why a stock should be left out ("" if it is fine)."""
    if len(frame) < MIN_SESSIONS:
        return f"only {len(frame)} sessions of history"
    value = float((frame["close"] * frame["volume"]).iloc[-252:].median())
    if value < MIN_DAILY_VALUE[market]:
        return f"thin trading: median {value / 1e6:.0f}M a day"
    gap = (frame["open"] / frame["close"].shift() - 1).iloc[1:]
    if gap.abs().max() > MAX_OPEN_GAP[market]:
        day = gap.abs().idxmax()
        return f"opened {gap[day]:+.0%} on {day.date()}: unadjusted corporate action?"
    return ""


async def check(
    service: MarketDataService, members: list[Member], market: MarketCode
) -> pd.DataFrame:
    limit = asyncio.Semaphore(4)

    async def one(symbol: str, sector: str, name: str) -> dict[str, str]:
        async with limit:
            try:
                result = await service.get_history(symbol, "10y", "1d", market)
                reason = KNOWN_BAD.get(symbol) or problem(result.series.frame, market)
            except Exception as exc:  # delisted or renamed: leave it out and say why
                reason = f"no data: {type(exc).__name__}"
        return {"symbol": symbol, "sector": sector, "excluded": reason, "name": name}

    return pd.DataFrame(await asyncio.gather(*(one(*m) for m in members)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--market", choices=[m.value for m in MarketCode], required=True)
    market = MarketCode(parser.parse_args().market)
    logging.basicConfig(level=logging.ERROR)
    base = get_settings()
    settings: Settings = base.model_copy(update={"data_dir": base.bulk_data_dir})
    agent = {"User-Agent": "Mozilla/5.0 (compatible; research-script/1.0)"}
    page = httpx.get(SOURCES[market], headers=agent, timeout=60, follow_redirects=True)
    page.raise_for_status()
    members = PARSERS[market](page.text)
    if len(members) < 400:
        raise SystemExit(f"Only {len(members)} members found: the source page changed its format")
    table = asyncio.run(check(MarketDataService(settings), members, market)).sort_values("symbol")
    UNIVERSE_DIR.mkdir(exist_ok=True)
    table.to_csv(UNIVERSE_DIR / f"{market.value}.csv", index=False, lineterminator="\n")
    kept = (table["excluded"] == "").sum()
    print(f"{market.value}: {len(table)} members, {kept} kept")
    print(table.loc[table["excluded"] != "", ["symbol", "excluded"]].to_string(index=False))


if __name__ == "__main__":
    main()
