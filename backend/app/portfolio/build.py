"""Rank every stock on the list for the latest finished trading day and save the result.

    python -m app.portfolio.build                # both markets
    python -m app.portfolio.build --markets US

The daily job runs this too. The site reads the saved ranking and sizes the portfolio for the chosen
risk setting, so a hosted server never has to download hundreds of stocks.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from app.backtest.metrics import compute_metrics, equity_curve
from app.config import Settings, get_settings
from app.data.markets import PROFILES, MarketCode, MarketProfile
from app.data.service import MarketDataService
from app.data.sessions import last_closed_session
from app.data.universes import index_universe, sectors_of
from app.paper.store import PaperStore, open_store
from app.portfolio.backtest import everything, picker, simulate
from app.portfolio.picker import RISK_WINDOW, RULES, STOCKS, stock_measures
from app.schemas.market import Period

log = logging.getLogger(__name__)

# Best average Sharpe ratio of four rules, over both markets and all risk settings, on data before
# UNSEEN_FROM. Results from that day on played no part in the choice.
RULE = "momentum"
UNSEEN_FROM = pd.Timestamp("2023-12-01")
CANDIDATES = 60  # saved per market: enough to replace every pick a user removes
CACHE_SECONDS = 20 * 3600
CHART_STEP = 5  # sessions between chart points


async def load_closes(
    service: MarketDataService, market: MarketCode, symbols: Sequence[str], period: Period
) -> pd.DataFrame:
    limit = asyncio.Semaphore(4)

    async def one(symbol: str) -> pd.Series | None:
        async with limit:
            try:
                return (await service.get_history(symbol, period, "1d", market)).series.frame["close"]
            except Exception as exc:  # one stock must not stop the others
                log.warning("no prices for %s: %s", symbol, exc)
                return None

    found = await asyncio.gather(*(one(s) for s in symbols))
    return pd.DataFrame({s: c for s, c in zip(symbols, found, strict=True) if c is not None})


def ranking(close: pd.DataFrame, sectors: Mapping[str, str]) -> dict[str, Any]:
    """The best candidates, best first, with the recent returns needed to size them."""
    measures = stock_measures(close)
    best = RULES[RULE](measures).sort_values(ascending=False, kind="stable").index[:CANDIDATES]
    best_measures = measures.loc[best].to_dict("index")
    recent = close[list(best)].pct_change(fill_method=None).iloc[-RISK_WINDOW:]
    return {
        "ranked_from": len(measures),
        "dates": [str(pd.Timestamp(d).date()) for d in recent.index],
        "candidates": [
            {
                "symbol": s,
                "sector": sectors.get(s),
                "close": float(close[s].iloc[-1]),
                "momentum": float(best_measures[s]["momentum"]),
                "volatility": float(best_measures[s]["volatility"]),
                "returns": [round(float(r), 6) for r in recent[s].fillna(0.0)],
            }
            for s in best
        ],
    }


def backtest_results(
    close: pd.DataFrame, index: pd.Series, profile: MarketProfile, sectors: Mapping[str, str]
) -> dict[str, Any]:
    """Backtest per risk setting next to two benchmarks, split at UNSEEN_FROM."""
    runs = {"equal_weight": simulate(close, profile, everything)}
    runs["index"] = index.pct_change(fill_method=None).reindex(runs["equal_weight"].index).fillna(0.0)
    for risk in STOCKS:
        runs[risk] = simulate(close, profile, picker(RULES[RULE], sectors, risk))

    def numbers(r: pd.Series) -> dict[str, float | None]:
        m = compute_metrics(r, risk_free=profile.risk_free_fallback)
        full = m.to_dict()
        return {k: full[k] for k in ("cagr", "sharpe", "volatility", "max_drawdown")}

    unseen = {k: r[r.index >= UNSEEN_FROM] for k, r in runs.items()}
    earlier = {k: r[r.index < UNSEEN_FROM] for k, r in runs.items()}
    curves = {k: equity_curve(r) for k, r in unseen.items()}
    days = curves["index"].index
    shown = sorted({*range(0, len(days), CHART_STEP), len(days) - 1})
    return {
        "start": str(earlier["index"].index[0].date()),
        "split": str(days[0].date()),
        "end": str(days[-1].date()),
        "dates": [str(days[i].date()) for i in shown],
        "equity": {k: [round(float(c.iloc[i]), 5) for i in shown] for k, c in curves.items()},
        "unseen": {k: numbers(r) for k, r in unseen.items()},
        "earlier": {k: numbers(r) for k, r in earlier.items()},
    }


async def build_portfolio(settings: Settings, store: PaperStore, market: MarketCode) -> str:
    """Save the ranking of the latest finished session; redo the backtest once a month."""
    now = datetime.now(UTC)
    as_of = str(last_closed_session(market, now))
    bulk = {"data_dir": settings.bulk_data_dir, "cache_ttl_daily_seconds": CACHE_SECONDS}
    service = MarketDataService(settings.model_copy(update=bulk))
    symbols, sectors, profile = index_universe(market), sectors_of(market), PROFILES[market]
    close = (await load_closes(service, market, symbols, "5y")).sort_index().loc[:as_of].ffill(limit=5)
    if close.empty or str(close.index[-1].date()) != as_of:
        raise RuntimeError(f"no prices for {as_of} yet")
    result = ranking(close, sectors)
    if result["ranked_from"] < len(symbols) / 2:
        raise RuntimeError(f"only {result['ranked_from']} of {len(symbols)} stocks have prices for {as_of}")
    store.save_ranking(market.value, as_of, result)
    note = f"portfolio ranking for {as_of} from {result['ranked_from']} stocks"
    tested = store.portfolio_test(market.value)
    if tested is None or tested["end"][:7] != as_of[:7]:
        close = (await load_closes(service, market, [*symbols, profile.benchmark], "10y")).sort_index()
        close = close.loc[:as_of]
        index = close.pop(profile.benchmark).dropna()
        close = close.reindex(index.index).ffill(limit=5)
        store.save_portfolio_test(market.value, backtest_results(close, index, profile, sectors))
        note += ", backtest refreshed"
    return note


async def run(markets: Sequence[MarketCode]) -> None:
    settings = get_settings()
    store = open_store(settings)
    try:
        for market in markets:
            log.info("%s: %s", market.value, await build_portfolio(settings, store, market))
    finally:
        store.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    codes = [m.value for m in MarketCode]
    parser.add_argument("--markets", nargs="+", choices=codes, default=codes)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("app.data.yahoo", "app.data.cleaning", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    asyncio.run(run([MarketCode(m) for m in parser.parse_args(argv).markets]))


if __name__ == "__main__":
    main()
