"""Build a suggested portfolio from 12-1 momentum, sector limits, and a volatility budget.

Stocks are ranked by the return from 12 months ago to 1 month ago. Each risk setting keeps a
fixed number of names, with a cap per sector. Weights follow inverse volatility and are capped.
Cash is the remainder after the stock sleeve is scaled so recent portfolio volatility meets the
risk setting's yearly swing limit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from app.backtest.metrics import compute_metrics, equity_curve
from app.data.markets import MarketProfile

TRADING_DAYS = 252
MOMENTUM_LOOKBACK = 252
MOMENTUM_SKIP = 21
VOL_WINDOW = 252
COV_WINDOW = 126
SPLIT = pd.Timestamp("2023-12-01")
BACKTEST_START = pd.Timestamp("2018-01-03")

DISCLAIMER = (
    "Automated research for education only, not investment advice. The backtest uses companies "
    "that are in the index today, so it leaves out ones that failed and looks better than an "
    "investor would have done."
)


@dataclass(frozen=True)
class RiskRule:
    name: str
    holdings: int
    sector_cap: int
    max_position: float
    target_volatility: float


RULES: dict[str, RiskRule] = {
    "conservative": RiskRule("conservative", 25, 7, 0.05, 0.10),
    "moderate": RiskRule("moderate", 15, 4, 0.10, 0.15),
    "aggressive": RiskRule("aggressive", 10, 3, 0.20, 0.25),
}


def align_to_benchmark(closes: pd.DataFrame, benchmark: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Put every stock on the benchmark calendar so lookbacks count trading sessions."""
    calendar = benchmark.dropna().index
    aligned = closes.reindex(calendar).ffill(limit=3)
    return aligned, benchmark.reindex(calendar)


def momentum_and_vol(closes: pd.DataFrame, as_of: pd.Timestamp | None = None) -> tuple[pd.Series, pd.Series]:
    """12-1 momentum and trailing yearly volatility, using prices through ``as_of``."""
    prices = closes if as_of is None else closes.loc[:as_of]
    if len(prices) <= MOMENTUM_LOOKBACK:
        empty = pd.Series(dtype=float)
        return empty, empty
    latest = prices.iloc[-1 - MOMENTUM_SKIP]
    earlier = prices.iloc[-1 - MOMENTUM_LOOKBACK]
    momentum = latest / earlier - 1
    vol = prices.pct_change().iloc[-VOL_WINDOW:].std() * np.sqrt(TRADING_DAYS)
    return momentum, vol


def rank_symbols(momentum: pd.Series, vol: pd.Series) -> list[str]:
    eligible = [
        symbol
        for symbol in momentum.index
        if np.isfinite(momentum[symbol]) and np.isfinite(vol.get(symbol, np.nan)) and vol[symbol] > 0
    ]
    return sorted(eligible, key=lambda symbol: float(momentum[symbol]), reverse=True)


def select_symbols(
    ranked: list[str],
    sectors: dict[str, str],
    rule: RiskRule,
    removed: set[str],
) -> list[str]:
    chosen: list[str] = []
    counts: dict[str, int] = {}
    for symbol in ranked:
        if symbol in removed:
            continue
        sector = sectors.get(symbol) or "Other"
        if counts.get(sector, 0) >= rule.sector_cap:
            continue
        chosen.append(symbol)
        counts[sector] = counts.get(sector, 0) + 1
        if len(chosen) == rule.holdings:
            break
    return chosen


def cap_weights(raw: pd.Series, cap: float) -> pd.Series:
    weights = raw.clip(lower=0).astype(float)
    if weights.sum() <= 0:
        return weights
    weights = weights / weights.sum()
    for _ in range(40):
        over = weights > cap + 1e-12
        if not bool(over.any()):
            break
        excess = float((weights[over] - cap).sum())
        weights[over] = cap
        free = ~over
        free_sum = float(weights[free].sum())
        if free_sum <= 0:
            break
        weights[free] = weights[free] + excess * weights[free] / free_sum
    return weights


def allocate(
    symbols: list[str],
    closes: pd.DataFrame,
    rule: RiskRule,
    as_of: pd.Timestamp | None = None,
) -> tuple[pd.Series, float, float]:
    """Return stock weights, cash weight, and expected yearly volatility."""
    prices = closes[symbols] if as_of is None else closes.loc[:as_of, symbols]
    returns = prices.pct_change().dropna(how="all")
    vol = returns.iloc[-VOL_WINDOW:].std() * np.sqrt(TRADING_DAYS)
    vol = vol.replace(0, np.nan).dropna()
    symbols = [symbol for symbol in symbols if symbol in vol.index]
    if not symbols:
        return pd.Series(dtype=float), 1.0, 0.0
    sleeve = cap_weights(1 / vol[symbols], rule.max_position)
    sample = returns[symbols].iloc[-COV_WINDOW:].dropna()
    if len(sample) < 40:
        expected = float(np.sqrt(((sleeve * vol[symbols]) ** 2).sum()))
    else:
        cov = LedoitWolf().fit(sample.to_numpy()).covariance_ * TRADING_DAYS
        expected = float(np.sqrt(sleeve.to_numpy() @ cov @ sleeve.to_numpy()))
    invested = 1.0 if expected <= rule.target_volatility or expected <= 0 else rule.target_volatility / expected
    weights = sleeve * invested
    cash = float(max(0.0, 1.0 - invested))
    realized = expected * invested
    return weights, cash, float(realized)


def _month_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    stamps = []
    previous = None
    for stamp in index:
        key = (stamp.year, stamp.month)
        if key != previous:
            stamps.append(stamp)
            previous = key
    return stamps


def _period_metrics(returns: pd.Series, risk_free: float) -> dict[str, float | None]:
    if returns.empty:
        return {"cagr": None, "sharpe": None, "volatility": None, "max_drawdown": None}
    metrics = compute_metrics(returns, risk_free=risk_free)
    return {
        "cagr": metrics.cagr,
        "sharpe": metrics.sharpe,
        "volatility": metrics.volatility,
        "max_drawdown": metrics.max_drawdown,
    }


def backtest_method(
    closes: pd.DataFrame,
    benchmark: pd.Series,
    sectors: dict[str, str],
    rule: RiskRule,
    profile: MarketProfile,
) -> dict[str, object]:
    """Monthly rebalance of the suggested stocks, equal weight, and the market index."""
    prices = closes.sort_index()
    if prices.empty:
        return {"start": None, "split": None, "end": None, "dates": [], "series": []}
    starts = [stamp for stamp in _month_starts(prices.index) if stamp >= BACKTEST_START]
    first_session = prices.index[prices.index >= BACKTEST_START]
    if len(first_session) and first_session[0] not in starts:
        starts = [first_session[0], *starts]
    # Need a full momentum window before the first rebalance.
    ready = prices.index[prices.index >= prices.index.min() + pd.Timedelta(days=380)]
    if len(ready) == 0:
        return {"start": None, "split": None, "end": None, "dates": [], "series": []}
    first_ready = ready[0]
    starts = [stamp for stamp in starts if stamp >= first_ready]
    if not starts:
        return {"start": None, "split": None, "end": None, "dates": [], "series": []}

    daily = prices.pct_change()
    bench = benchmark.reindex(prices.index).ffill()
    bench_ret = bench.pct_change()
    port = pd.Series(0.0, index=prices.index)
    equal = pd.Series(0.0, index=prices.index)
    prev_w = pd.Series(0.0, index=prices.columns)
    prev_eq = pd.Series(0.0, index=prices.columns)
    cost = profile.round_trip_cost_bps / 2 / 1e4

    rebalance_at = set(starts)
    current_w = prev_w
    current_eq = prev_eq
    for i, stamp in enumerate(prices.index):
        if stamp in rebalance_at and i > 0:
            # Use the prior session so the rebalance does not see today's close.
            prior = prices.index[i - 1]
            momentum, vol = momentum_and_vol(prices, prior)
            ranked = [symbol for symbol in rank_symbols(momentum, vol) if float(momentum[symbol]) > 0]
            chosen = select_symbols(ranked, sectors, rule, set())
            weights, cash, _ = allocate(chosen, prices, rule, prior)
            target = pd.Series(0.0, index=prices.columns)
            target.loc[weights.index] = weights
            turnover = float((target - current_w).abs().sum())
            current_w = target
            available = [symbol for symbol in prices.columns if pd.notna(prices.at[prior, symbol])]
            eq = pd.Series(0.0, index=prices.columns)
            if available:
                eq.loc[available] = 1 / len(available)
            eq_turn = float((eq - current_eq).abs().sum())
            current_eq = eq
            # Costs land on the rebalance session; returns use the weights chosen the day before.
            port.loc[stamp] -= turnover * cost
            equal.loc[stamp] -= eq_turn * cost
        if i == 0:
            continue
        day = daily.loc[stamp].fillna(0.0)
        port.loc[stamp] += float((current_w * day).sum())
        equal.loc[stamp] += float((current_eq * day).sum())

    index_ret = bench_ret.fillna(0.0)
    start = starts[0]
    port = port.loc[start:]
    equal = equal.loc[start:]
    index_ret = index_ret.loc[start:]
    split = SPLIT if SPLIT > start else start + (prices.index.max() - start) / 2

    def pack(key: str, label: str, returns: pd.Series) -> dict[str, object]:
        window = returns.loc[split:]
        equity = equity_curve(window)
        earlier = returns.loc[: split - pd.Timedelta(days=1)]
        return {
            "key": key,
            "label": label,
            "equity": [round(float(v), 5) for v in equity.tolist()],
            "unseen": _period_metrics(window, profile.risk_free_fallback),
            "earlier": _period_metrics(earlier, profile.risk_free_fallback),
        }

    chart_index = equity_curve(port.loc[split:]).index
    return {
        "start": str(start.date()),
        "split": str(pd.Timestamp(split).date()),
        "end": str(prices.index.max().date()),
        "dates": [str(stamp.date()) for stamp in chart_index],
        "series": [
            pack("portfolio", "This portfolio", port),
            pack("equal_weight", "Every stock equally", equal),
            pack("benchmark", "Market index", index_ret),
        ],
    }


def build_portfolio(
    closes: pd.DataFrame,
    benchmark: pd.Series,
    sectors: dict[str, str],
    names: dict[str, str],
    fund_counts: dict[str, int] | None,
    profile: MarketProfile,
    risk_profile: str,
    added: list[str],
    removed: list[str],
) -> dict[str, object]:
    rule = RULES[risk_profile]
    closes, benchmark = align_to_benchmark(closes, benchmark)
    momentum, vol = momentum_and_vol(closes)
    ranked = rank_symbols(momentum, vol)
    rank_of = {symbol: i + 1 for i, symbol in enumerate(ranked)}
    removed_set = {symbol.upper() for symbol in removed}
    rising = [symbol for symbol in ranked if float(momentum[symbol]) > 0]
    chosen = select_symbols(rising, sectors, rule, removed_set)
    extras = []
    problems: dict[str, str] = {}
    for raw in added:
        symbol = raw.upper()
        if symbol in chosen or symbol in extras:
            continue
        if symbol not in closes.columns or closes[symbol].dropna().empty:
            problems[symbol] = "No usable price history for this stock."
            continue
        extras.append(symbol)
    held = chosen + extras
    weights, cash, expected = allocate(held, closes, rule)
    as_of = closes.index.max()
    holdings = []
    for symbol in held:
        if symbol not in weights.index:
            continue
        holdings.append(
            {
                "symbol": symbol,
                "name": names.get(symbol) or symbol,
                "sector": sectors.get(symbol),
                "weight": float(weights[symbol]),
                "close": float(closes[symbol].dropna().iloc[-1]),
                "momentum": float(momentum[symbol]) if symbol in momentum.index else None,
                "volatility": float(vol[symbol]) if symbol in vol.index else None,
                "rank": rank_of.get(symbol),
                "funds": None if fund_counts is None else int(fund_counts.get(symbol, 0)),
                "added": symbol in extras,
            }
        )
    holdings.sort(key=lambda row: float(row["weight"]), reverse=True)
    return {
        "market": profile.code.value,
        "risk_profile": rule.name,
        "currency_symbol": profile.currency_symbol,
        "as_of": str(as_of.date()),
        "ranked_from": len(ranked),
        "holdings": holdings,
        "cash": cash,
        "expected_volatility": expected,
        "target_volatility": rule.target_volatility,
        "max_position": rule.max_position,
        "problems": problems,
        "backtest": backtest_method(closes, benchmark, sectors, rule, profile),
        "disclaimer": DISCLAIMER,
    }
