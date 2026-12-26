"""Deterministic tools the agents call. Pure functions (no I/O, no LLM), unit tested.

All numbers an agent reports come from here or from the Phase 1-4 services; the LLM only
explains them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.analysis import (
    Action,
    Decision,
    ForecastResult,
    FundamentalResult,
    Horizon,
    RiskProfile,
    RiskResult,
    SentimentResult,
    TechnicalResult,
    Trend,
    VolatilityResult,
)
from app.schemas.fundamentals import Fundamentals

HORIZON_DAYS: dict[str, int] = {"1M": 21, "3M": 63, "12M": 252}


def num(value: Any) -> float | None:
    """Finite float or None (NaN, NA, inf, missing -> None)."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _sign(value: float | None) -> float:
    return 0.0 if value is None or value == 0 else math.copysign(1.0, value)


# --- technical ------------------------------------------------------------------------------

TECHNICAL_WEIGHTS = {
    "above_sma200": 0.30,
    "golden_cross": 0.20,
    "momentum_63": 0.30,
    "macd": 0.10,
    "rsi": 0.10,
}


def technical_signals(last: pd.Series) -> tuple[Trend, float, dict[str, float]]:
    """(trend, score in -1..1, per-signal values in -1..1) from the latest feature row."""
    dist_200 = num(last.get("dist_sma_200"))
    cross = num(last.get("sma_50_vs_200"))
    mom = num(last.get("mom_63"))
    hv = num(last.get("hv_20"))
    rsi = num(last.get("rsi_14"))
    parts = {
        "above_sma200": _sign(dist_200),
        "golden_cross": _sign(cross),
        # 3-month return in units of its expected size, so calm and wild stocks compare fairly
        "momentum_63": float(np.clip(mom / (hv * math.sqrt(63 / 252)), -1, 1))
        if mom is not None and hv
        else 0.0,
        "macd": _sign(num(last.get("macd_hist"))),
        # mean reversion at the extremes only
        "rsi": 1.0 if rsi is not None and rsi < 30 else -1.0 if rsi is not None and rsi > 70 else 0.0,
    }
    score = round(sum(TECHNICAL_WEIGHTS[k] * v for k, v in parts.items()), 4)
    if parts["above_sma200"] > 0 and parts["golden_cross"] > 0:
        trend: Trend = "up"
    elif parts["above_sma200"] < 0 and parts["golden_cross"] < 0:
        trend = "down"
    else:
        trend = "sideways"
    return trend, score, parts


def _merge_levels(levels: list[float], merge_pct: float) -> list[float]:
    kept: list[float] = []
    for level in levels:
        if all(abs(level / k - 1) > merge_pct for k in kept):
            kept.append(level)
    return kept


def support_resistance(
    frame: pd.DataFrame, lookback: int = 120, order: int = 5, max_levels: int = 3, merge_pct: float = 0.015
) -> tuple[list[float], list[float]]:
    """Swing lows below / swing highs above the last close, nearest first.

    A swing low is a bar whose low is the lowest of the `order` bars on each side.
    """
    tail = frame.iloc[-lookback:]
    if len(tail) < 2 * order + 1:
        return [], []
    lows, highs = tail["low"].to_numpy(dtype=float), tail["high"].to_numpy(dtype=float)
    last = float(tail["close"].iloc[-1])
    pivot_lows = [
        lows[i] for i in range(order, len(lows) - order) if lows[i] == lows[i - order : i + order + 1].min()
    ]
    pivot_highs = [
        highs[i]
        for i in range(order, len(highs) - order)
        if highs[i] == highs[i - order : i + order + 1].max()
    ]
    support = _merge_levels(sorted((p for p in pivot_lows if p < last), reverse=True), merge_pct)
    resistance = _merge_levels(sorted(p for p in pivot_highs if p > last), merge_pct)
    return [round(p, 2) for p in support[:max_levels]], [round(p, 2) for p in resistance[:max_levels]]


# --- fundamentals ---------------------------------------------------------------------------

# (field, good, bad). Absolute thresholds: a placeholder until sector-relative data is available.
FUNDAMENTAL_RULES: list[tuple[str, Callable[[float], bool], Callable[[float], bool]]] = [
    ("profit_margin", lambda v: v > 0.15, lambda v: v < 0),
    ("return_on_equity", lambda v: v > 0.15, lambda v: v < 0.05),
    ("debt_to_equity", lambda v: v < 0.5, lambda v: v > 2.0),
    ("revenue_growth", lambda v: v > 0.10, lambda v: v < 0),
    ("earnings_growth", lambda v: v > 0.10, lambda v: v < 0),
    ("trailing_pe", lambda v: 0 < v < 15, lambda v: v <= 0 or v > 40),
    ("free_cash_flow", lambda v: v > 0, lambda v: v < 0),
]
MIN_FUNDAMENTAL_METRICS = 3
EARNINGS_WINDOW_SESSIONS = 5


def sessions_until(as_of: date, when: date | None) -> int | None:
    """Business days from `as_of` (exclusive) to `when` (inclusive); None if past or unknown."""
    if when is None or when < as_of:
        return None
    one_day = timedelta(days=1)
    return int(np.busday_count(as_of + one_day, when + one_day))


_HIGHER_BETTER = ("profit_margin", "return_on_equity", "revenue_growth", "earnings_growth", "free_cash_flow")
_LOWER_BETTER = ("debt_to_equity", "trailing_pe")


def _peer_score(value: float, peers: list[float], higher_better: bool) -> float | None:
    if len(peers) < 3:
        return None
    below = sum(p < value for p in peers)
    equal = sum(p == value for p in peers)
    percentile = (below + 0.5 * equal) / len(peers)
    signed = percentile if higher_better else 1 - percentile
    return round(2 * signed - 1, 4)


def fundamental_assessment(
    f: Fundamentals | None, as_of: date, peers: list[Fundamentals] | None = None
) -> FundamentalResult:
    if f is None:
        return FundamentalResult(
            available=False, score=0.0, flags=["no fundamentals from the data provider"], summary=""
        )
    days = sessions_until(as_of, f.next_earnings_date)
    flags: list[str] = []
    if days is not None and days <= EARNINGS_WINDOW_SESSIONS:
        flags.append(f"earnings in {days} sessions")
    if not f.is_equity:
        flags.append(f"{f.quote_type or 'this instrument'} has no company fundamentals")
        return FundamentalResult(
            available=False,
            score=0.0,
            flags=flags,
            next_earnings_date=f.next_earnings_date,
            sessions_to_earnings=days,
            summary="",
        )
    metrics: dict[str, float] = {}
    points: list[float] = []
    for field, good, bad in FUNDAMENTAL_RULES:
        value = num(getattr(f, field))
        if value is None:
            continue
        metrics[field] = value
        points.append(1.0 if good(value) else -1.0 if bad(value) else 0.0)
    if (fcf := metrics.get("free_cash_flow")) is not None and fcf < 0:
        flags.append("negative free cash flow")
    if (de := metrics.get("debt_to_equity")) is not None and de > 2.0:
        flags.append("high leverage (debt/equity above 2)")
    if (pm := metrics.get("profit_margin")) is not None and pm < 0:
        flags.append("loss-making (negative profit margin)")
    if (pe := metrics.get("trailing_pe")) is not None and pe > 40:
        flags.append("rich valuation (P/E above 40)")

    peer_rows = [p for p in peers or [] if p.is_equity and p.symbol != f.symbol]
    peer_medians: dict[str, float] = {}
    peer_points: list[float] = []
    for field in (*_HIGHER_BETTER, *_LOWER_BETTER):
        value = metrics.get(field)
        sample = [v for p in peer_rows if (v := num(getattr(p, field))) is not None]
        if field == "trailing_pe":
            sample = [v for v in sample if v > 0]
            if value is not None and value <= 0:
                value = None
        if value is None or len(sample) < 3:
            continue
        peer_medians[field] = round(float(np.median(sample)), 4)
        scored = _peer_score(value, sample, field in _HIGHER_BETTER)
        if scored is not None:
            peer_points.append(scored)
    use_peers = len(peer_points) >= MIN_FUNDAMENTAL_METRICS
    scored_points = peer_points if use_peers else points
    available = len(scored_points) >= MIN_FUNDAMENTAL_METRICS
    if not available:
        flags.append("too few fundamental metrics to score")
    if use_peers:
        flags.append(f"scored against {len(peer_rows)} sector peers")
    else:
        flags.append("absolute thresholds, not compared with sector peers")
    return FundamentalResult(
        available=available,
        score=round(float(np.mean(scored_points)), 4) if available else 0.0,
        metrics=metrics,
        peer_count=len(peer_rows) if use_peers else 0,
        peer_medians=peer_medians if use_peers else {},
        flags=flags,
        next_earnings_date=f.next_earnings_date,
        sessions_to_earnings=days,
        summary="",
    )


# --- risk -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskParams:
    target_vol: float  # annualized volatility the position is sized to
    max_position: float  # share of the portfolio at or below target vol
    atr_multiple: float  # stop distance in ATRs


RISK_PARAMS: dict[str, RiskParams] = {
    "conservative": RiskParams(0.10, 0.05, 2.0),
    "moderate": RiskParams(0.15, 0.10, 2.5),
    "aggressive": RiskParams(0.25, 0.20, 3.0),
}
REWARD_TO_RISK = 2.0  # take-profit distance = 2 x stop distance
# Volatility outlook acts on sizing only when it is confident AND was accurate at that
# confidence out of sample.
VOL_OUTLOOK_ACT_PROB = 0.65
VOL_OUTLOOK_MIN_ACCURACY = 0.7
VOL_OUTLOOK_SIZE_FACTOR = 0.75

# penalty in 0..1 subtracted (times its weight) from the composite score
VOL_PENALTY: dict[str, dict[str, float]] = {
    "low": {"conservative": 0.0, "moderate": 0.0, "aggressive": 0.0},
    "normal": {"conservative": 0.0, "moderate": 0.0, "aggressive": 0.0},
    "high": {"conservative": 1.0, "moderate": 0.5, "aggressive": 0.25},
    "crisis": {"conservative": 1.0, "moderate": 1.0, "aggressive": 0.5},
}


def vol_target_size(vol: float | None, params: RiskParams) -> float:
    """Share of portfolio so the position's volatility is at most the profile's target."""
    if vol is None or vol <= 0:
        return params.max_position / 2  # unknown risk: half size
    return params.max_position * min(1.0, params.target_vol / vol)


def atr_stops(close: float, atr: float | None, multiple: float) -> tuple[float | None, float | None]:
    if atr is None or atr <= 0:
        return None, None
    stop = close - multiple * atr
    return round(max(stop, 0.0), 2), round(close + REWARD_TO_RISK * multiple * atr, 2)


def max_drawdown(close: pd.Series) -> float | None:
    close = close.dropna()
    if len(close) < 2:
        return None
    return float((close / close.cummax() - 1).min())


# --- decision -------------------------------------------------------------------------------

NO_MODEL_CONFIDENCE_FACTOR = 0.8
EARNINGS_CONFIDENCE_CAP = 0.5
SHORT_HISTORY_SESSIONS = 60  # same threshold as features/service.py
SHORT_HISTORY_CONFIDENCE_CAP = 0.3


def decide(
    *,
    forecast: ForecastResult | None,
    technical: TechnicalResult | None,
    fundamental: FundamentalResult | None,
    sentiment: SentimentResult | None,
    volatility: VolatilityResult | None,
    risk: RiskResult,
    horizon: Horizon,
    risk_profile: RiskProfile,
    weights: dict[str, float],
    weak_forecast_weight: float,
    threshold: float,
    confidence_scale: float,
    history_sessions: int | None = None,
) -> Decision:
    """Composite score -> action and confidence (spec: references/agent-graph.md, Decision logic).

    The rationale is filled in afterwards (LLM or template); it never changes the action.
    """
    w = dict(weights)
    notes: list[str] = []
    has_model = forecast is not None and forecast.probs is not None
    f_val = 0.0
    if forecast is None or forecast.probs is None:
        w["forecast"] = 0.0
        notes.append("No validated signal model: the forecast weight is 0.")
    else:
        f_val = forecast.probs.get("buy", 0.0) - forecast.probs.get("sell", 0.0)
        bt, bh = forecast.backtest_sharpe, forecast.backtest_bh_sharpe
        if bt is None or bh is None or bt < bh:
            w["forecast"] = weak_forecast_weight
            notes.append(
                "The signal model's out-of-sample backtest does not beat buy-and-hold: "
                f"forecast weight reduced to {weak_forecast_weight}."
            )
    t_val = technical.score if technical else 0.0
    u_val = fundamental.score if fundamental and fundamental.available else 0.0
    s_val = sentiment.score if sentiment else 0.0
    regime = volatility.regime if volatility else None
    v_val = VOL_PENALTY[regime][risk_profile] if regime else 0.0
    for name, present in (
        ("technical", technical),
        ("fundamental", fundamental and fundamental.available),
        ("sentiment", sentiment and sentiment.method != "none"),
        ("volatility", regime),
    ):
        if not present:
            notes.append(f"No {name} input: it contributes 0.")
    components = {
        "forecast": round(w["forecast"] * f_val, 4),
        "technical": round(w["technical"] * t_val, 4),
        "fundamental": round(w["fundamental"] * u_val, 4),
        "sentiment": round(w["sentiment"] * s_val, 4),
        "volatility": round(-w["volatility"] * v_val, 4) + 0.0,  # + 0.0 turns -0.0 into 0.0
    }
    score = round(sum(components.values()), 4)
    action: Action = "buy" if score > threshold else "sell" if score < -threshold else "hold"
    if action == "buy" and not risk.allow_buy:
        action = "hold"
        notes.extend(f"Risk manager veto: {v}" for v in risk.vetoes)

    if action == "hold":
        confidence = max(0.0, 1 - abs(score) / threshold) if threshold > 0 else 0.0
    else:
        confidence = min(1.0, abs(score) * confidence_scale)
    if not has_model:
        confidence *= NO_MODEL_CONFIDENCE_FACTOR
    sessions = fundamental.sessions_to_earnings if fundamental else None
    if sessions is not None and sessions <= EARNINGS_WINDOW_SESSIONS and confidence > EARNINGS_CONFIDENCE_CAP:
        confidence = EARNINGS_CONFIDENCE_CAP
        notes.append(
            f"Earnings within {EARNINGS_WINDOW_SESSIONS} sessions: "
            f"confidence capped at {EARNINGS_CONFIDENCE_CAP}."
        )

    if (
        history_sessions is not None
        and history_sessions < SHORT_HISTORY_SESSIONS
        and confidence > SHORT_HISTORY_CONFIDENCE_CAP
    ):
        confidence = SHORT_HISTORY_CONFIDENCE_CAP
        notes.append(
            f"Only {history_sessions} sessions of price history: confidence capped at "
            f"{SHORT_HISTORY_CONFIDENCE_CAP}."
        )

    entry_zone = None
    if action == "buy" and technical is not None:
        close = technical.last_close
        floor = risk.stop_loss if risk.stop_loss is not None else close * 0.95
        nearest = next((s for s in technical.support if s > floor), None)
        low = nearest if nearest is not None else round((floor + close) / 2, 2)
        entry_zone = (round(low, 2), round(close, 2))
    return Decision(
        action=action,
        score=score,
        threshold=threshold,
        components=components,
        weights=w,
        confidence=round(confidence, 4),
        entry_zone=entry_zone,
        stop_loss=risk.stop_loss if action != "sell" else None,
        take_profit=risk.take_profit if action != "sell" else None,
        position_size_pct=round(risk.position_size_pct, 4) if action == "buy" else 0.0,
        horizon=horizon,
        notes=notes,
    )
