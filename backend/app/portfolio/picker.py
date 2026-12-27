"""Pick and size a portfolio for a risk setting. The backtest and the live site use the same code.

1. Rank the stocks with a fixed rule computed from past prices only.
2. Take the best ones, with a limit per sector.
3. Give calmer stocks more weight, up to the most the risk setting allows in one stock.
4. Keep the rest in cash when the portfolio would swing more than the risk setting's target.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.agents.tools import RISK_PARAMS

TRADING_DAYS = 252
MIN_SESSIONS = TRADING_DAYS + 1
RISK_WINDOW = 126  # sessions used to measure volatility and how stocks move together
SECTOR_SHARE = 0.3  # of the number of stocks
STOCKS = {"conservative": 25, "moderate": 15, "aggressive": 10}


@dataclass(frozen=True)
class Weights:
    stocks: pd.Series  # share of the portfolio; the rest is cash
    volatility: float  # expected yearly volatility of the whole portfolio, cash included

    @property
    def cash(self) -> float:
        return 1.0 - float(self.stocks.sum())


def stock_measures(close: pd.DataFrame) -> pd.DataFrame:
    """Per stock, from closes up to the decision day: 12-1 month momentum and yearly volatility."""
    known = close.iloc[-MIN_SESSIONS:]
    known = known.loc[:, known.notna().all()] if len(known) == MIN_SESSIONS else known.iloc[:, :0]
    returns = known.pct_change().iloc[1:]
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    out = pd.DataFrame({"momentum": known.iloc[-22] / known.iloc[0] - 1, "volatility": vol})
    return out[out["volatility"] > 0]


RULES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "momentum": lambda m: m["momentum"].rank(pct=True),
    "low_volatility": lambda m: (-m["volatility"]).rank(pct=True),
    "momentum_per_risk": lambda m: (m["momentum"] / m["volatility"]).rank(pct=True),
    "momentum_and_low_volatility": lambda m: (
        (m["momentum"].rank(pct=True) + (-m["volatility"]).rank(pct=True)) / 2
    ),
}


def pick(scores: pd.Series, sectors: Mapping[str, str], count: int) -> list[str]:
    """Best `count` stocks, at most SECTOR_SHARE of them from one sector."""
    limit = max(1, int(count * SECTOR_SHARE))
    used: dict[str, int] = {}
    out: list[str] = []
    for symbol in scores.sort_values(ascending=False, kind="stable").index:
        sector = sectors.get(symbol, symbol)
        if used.get(sector, 0) < limit:
            out.append(symbol)
            used[sector] = used.get(sector, 0) + 1
        if len(out) == count:
            break
    return out


def capped(raw: pd.Series, cap: float) -> pd.Series:
    """Scale to a sum of 1 with no value above `cap`; the excess goes to the others (else to cash)."""
    w = raw / raw.sum()
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        free = w < cap - 1e-12
        excess = float((w[over] - cap).sum())
        w[over] = cap
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w.clip(upper=cap)


def size(returns: pd.DataFrame, symbols: Sequence[str], risk: str) -> Weights:
    """Weights for `symbols` from their recent daily returns."""
    params = RISK_PARAMS[risk]
    recent = returns[list(symbols)].iloc[-RISK_WINDOW:]
    vol = recent.std().clip(lower=1e-4)
    w = capped(1 / vol, params.max_position)
    cov = recent.cov().fillna(0.0).to_numpy() * TRADING_DAYS
    expected = float(np.sqrt(max(w.to_numpy() @ cov @ w.to_numpy(), 0.0)))
    scale = min(1.0, params.target_vol / expected) if expected > 0 else 1.0
    return Weights(w * scale, expected * scale)


def saved_order(ranking: Mapping[str, Any], risk: str) -> tuple[list[str], float]:
    """From a saved ranking: symbols, best first, and the share of the usual amount to invest.

    They come from the learning agent for risk settings where it passed its test, else from the rule.
    """
    agent = ranking.get("agent", {}).get(risk)
    if agent:
        return list(agent["symbols"]), float(agent["invested"])
    symbols = [c["symbol"] for c in ranking["candidates"]]
    return symbols[: ranking.get("ruled", len(symbols))], 1.0


def saved_picks(ranking: Mapping[str, Any], risk: str, remove: Collection[str] = ()) -> list[str]:
    order, _ = saved_order(ranking, risk)
    scores = pd.Series({s: float(-i) for i, s in enumerate(order) if s not in remove}, dtype=float)
    sectors = {c["symbol"]: c["sector"] or c["symbol"] for c in ranking["candidates"]}
    return pick(scores, sectors, STOCKS[risk])
