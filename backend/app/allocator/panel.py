"""What the portfolio agent sees each day, and how its action becomes a portfolio.

The action adjusts the fixed rule instead of replacing it: one number per signal says how much to add
to (or take from) that signal when ranking stocks, and one says how much to hold back as cash. An action
of zeros is exactly the rule's portfolio. Limits per stock, per sector and on volatility always apply.

Everything for day t uses closes up to t only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.agents.tools import RISK_PARAMS
from app.portfolio.picker import MIN_SESSIONS, RISK_WINDOW, SECTOR_SHARE, STOCKS, TRADING_DAYS

SIGNALS = ("momentum", "momentum_6m", "reversal_1m", "low_volatility", "near_high", "steady_trend")
MARKET_STATE = (
    "mix_1m", "mix_3m", "mix_12m", "mix_vol_1m", "mix_vol_6m", "mix_drawdown", "breadth", "dispersion",
    "togetherness",
    *(f"{s}_paid_3m" for s in SIGNALS),
    *(f"{s}_paid_12m" for s in SIGNALS),
)  # fmt: skip
RISKS = tuple(STOCKS)
ACTIONS = len(SIGNALS) + 1  # the last one is cash
MAX_CASH_CUT = 0.7  # the agent can hold back at most this share of what the rule would invest
TOP_SHARE = 0.2  # a signal "paid" when its best fifth of stocks beat the average stock


@dataclass(frozen=True)
class Panel:
    dates: pd.DatetimeIndex
    symbols: list[str]
    sectors: np.ndarray  # integer code per stock
    returns: np.ndarray  # (days, stocks); missing days are 0
    valid: np.ndarray  # (days, stocks): enough history to be picked
    signals: np.ndarray  # (days, stocks, signals): rank among the valid stocks, -0.5 to 0.5
    state: np.ndarray  # (days, market state)


def build_panel(close: pd.DataFrame, sectors: Mapping[str, str]) -> Panel:
    returns = close.pct_change(fill_method=None)
    yearly = np.sqrt(TRADING_DAYS)
    full = close.notna().rolling(MIN_SESSIONS).sum() == MIN_SESSIONS
    vol = returns.rolling(TRADING_DAYS).std() * yearly
    valid = full & (vol > 0)
    momentum = close.shift(21) / close.shift(TRADING_DAYS) - 1
    raw = {
        "momentum": momentum,
        "momentum_6m": close.shift(21) / close.shift(126) - 1,
        "reversal_1m": -(close / close.shift(21) - 1),
        "low_volatility": -vol,
        "near_high": close / close.rolling(TRADING_DAYS).max(),
        "steady_trend": momentum / vol,
    }
    ranks = [raw[s].where(valid).rank(axis=1, pct=True) - 0.5 for s in SIGNALS]

    known = returns.where(valid.shift(1, fill_value=False))
    mix = known.mean(axis=1).fillna(0.0)
    level = (1 + mix).cumprod()
    paid = {  # yesterday's best fifth, today's return
        s: (known.where(r.shift(1) > 0.5 - TOP_SHARE).mean(axis=1) - mix).fillna(0.0)
        for s, r in zip(SIGNALS, ranks, strict=True)
    }
    mix_vol = mix.rolling(21).std() * yearly
    above = (close > close.rolling(200).mean()).where(valid)
    state = {
        "mix_1m": level / level.shift(21) - 1,
        "mix_3m": level / level.shift(63) - 1,
        "mix_12m": level / level.shift(252) - 1,
        "mix_vol_1m": mix_vol,
        "mix_vol_6m": mix.rolling(126).std() * yearly,
        "mix_drawdown": level / level.rolling(252, min_periods=1).max() - 1,
        "breadth": above.mean(axis=1),
        "dispersion": (close / close.shift(21) - 1).where(valid).std(axis=1),
        "togetherness": mix_vol / (known.rolling(21).std().mean(axis=1) * yearly),
        **{f"{s}_paid_3m": paid[s].rolling(63, min_periods=21).sum() for s in SIGNALS},
        **{f"{s}_paid_12m": paid[s].rolling(252, min_periods=21).sum() for s in SIGNALS},
    }
    codes = pd.factorize(pd.Series([sectors.get(s, s) for s in close.columns]))[0]
    return Panel(
        dates=pd.DatetimeIndex(close.index),
        symbols=[str(s) for s in close.columns],
        sectors=codes,
        returns=returns.fillna(0.0).to_numpy(dtype=np.float64),
        valid=valid.to_numpy(dtype=bool),
        signals=np.stack([r.fillna(-0.5).to_numpy(dtype=np.float32) for r in ranks], axis=2),
        state=pd.DataFrame(state)[list(MARKET_STATE)].to_numpy(dtype=np.float64),
    )


def scores(panel: Panel, t: int, action: np.ndarray, allowed: np.ndarray | None = None) -> np.ndarray:
    """Higher is better; -inf for a stock that cannot be picked. The rule is momentum alone."""
    tilt = np.clip(action[: len(SIGNALS)], -1, 1).astype(np.float64)
    tilt[0] += 1.0
    out = panel.signals[t] @ tilt
    can = panel.valid[t] if allowed is None else panel.valid[t] & allowed
    result: np.ndarray = np.where(can, out, -np.inf)
    return result


def invested_share(action: np.ndarray) -> float:
    return 1.0 - MAX_CASH_CUT * float(np.clip(-action[-1], 0.0, 1.0))


def _pick(score: np.ndarray, sectors: np.ndarray, count: int) -> list[int]:
    limit = max(1, int(count * SECTOR_SHARE))
    used: dict[int, int] = {}
    out: list[int] = []
    for i in np.argsort(-score, kind="stable"):
        if score[i] == -np.inf:
            break
        sector = sectors[i]
        if used.get(sector, 0) < limit:
            out.append(int(i))
            used[sector] = used.get(sector, 0) + 1
            if len(out) == count:
                break
    return out


def _size(recent: np.ndarray, risk: str) -> np.ndarray:
    """app.portfolio.picker.size on arrays; the training loop calls it hundreds of thousands of times."""
    params = RISK_PARAMS[risk]
    cov = np.atleast_2d(np.cov(recent, rowvar=False))
    w = 1 / np.maximum(np.sqrt(np.diag(cov)), 1e-4)
    w = w / w.sum()
    cap = params.max_position
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        free = w < cap - 1e-12
        excess = (w[over] - cap).sum()
        w[over] = cap
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    w = np.minimum(w, cap)
    expected = float(np.sqrt(max(float(w @ cov @ w) * TRADING_DAYS, 0.0)))
    out: np.ndarray = w * (min(1.0, params.target_vol / expected) if expected > 0 else 1.0)
    return out


def portfolio(
    panel: Panel, t: int, action: np.ndarray, risk: str, allowed: np.ndarray | None = None
) -> np.ndarray:
    """Weight per stock decided after the close of day t; what is left is cash."""
    chosen = _pick(scores(panel, t, action, allowed), panel.sectors, STOCKS[risk])
    out = np.zeros(len(panel.symbols))
    if chosen:
        recent = panel.returns[max(t + 1 - RISK_WINDOW, 0) : t + 1][:, chosen]
        out[chosen] = _size(recent, risk) * invested_share(action)
    return out


def observe(state: np.ndarray, risks: Sequence[int], previous: np.ndarray) -> np.ndarray:
    """Network input: scaled market state, which risk level, and the action before this one."""
    risk = np.eye(len(RISKS))[list(risks)]
    return np.concatenate([state, risk, previous], axis=1).astype(np.float32)


OBSERVATIONS = len(MARKET_STATE) + len(RISKS) + ACTIONS
