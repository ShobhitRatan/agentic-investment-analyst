from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.agents import tools
from app.agents.verify import allowed_numbers, verify_numbers
from app.schemas.analysis import (
    ForecastResult,
    FundamentalResult,
    RiskResult,
    SentimentResult,
    TechnicalResult,
    VolatilityResult,
)
from app.schemas.fundamentals import Fundamentals

# --- technical ------------------------------------------------------------------------------


def row(**values: float) -> pd.Series:
    return pd.Series(values, dtype=float)


def test_technical_signals_up_down_and_missing() -> None:
    up = row(dist_sma_200=0.1, sma_50_vs_200=0.05, mom_63=0.2, hv_20=0.2, macd_hist=0.5, rsi_14=55)
    trend, score, parts = tools.technical_signals(up)
    assert trend == "up" and score == pytest.approx(0.9)  # momentum capped at +1, RSI neutral
    assert parts["momentum_63"] == 1.0

    down = row(dist_sma_200=-0.1, sma_50_vs_200=-0.05, mom_63=-0.02, hv_20=0.2, macd_hist=-0.5, rsi_14=25)
    trend, score, _ = tools.technical_signals(down)
    assert trend == "down" and -1 <= score < 0

    trend, score, _ = tools.technical_signals(row(rsi_14=float("nan")))
    assert trend == "sideways" and score == 0.0


def test_support_resistance_are_nearest_first() -> None:
    n = 120
    t = np.arange(n)
    close = 100 + 10 * np.sin(t / 8)  # swings between 90 and 110
    frame = pd.DataFrame({"close": close, "high": close + 1, "low": close - 1})
    frame.loc[n - 1, ["close", "high", "low"]] = [100.0, 100.5, 99.5]
    support, resistance = tools.support_resistance(frame)
    assert support and resistance
    assert all(s < 100 for s in support) and all(r > 100 for r in resistance)
    assert support == sorted(support, reverse=True) and resistance == sorted(resistance)
    assert tools.support_resistance(frame.iloc[:5]) == ([], [])


# --- fundamentals ---------------------------------------------------------------------------

STRONG = Fundamentals(
    symbol="X",
    quote_type="EQUITY",
    profit_margin=0.25,
    return_on_equity=0.3,
    debt_to_equity=0.3,
    revenue_growth=0.15,
    earnings_growth=0.2,
    trailing_pe=12,
    free_cash_flow=1e9,
)


def test_fundamental_assessment_scores_and_flags() -> None:
    good = tools.fundamental_assessment(STRONG, date(2026, 12, 4))
    assert good.available and good.score == 1.0
    assert "absolute thresholds, not compared with sector peers" in good.flags

    weak = STRONG.model_copy(update={"profit_margin": -0.1, "debt_to_equity": 3.0, "free_cash_flow": -5.0})
    bad = tools.fundamental_assessment(weak, date(2026, 12, 4))
    assert bad.score < good.score
    assert {"negative free cash flow", "high leverage (debt/equity above 2)"} <= set(bad.flags)

    etf = tools.fundamental_assessment(Fundamentals(symbol="SPY", quote_type="ETF"), date(2026, 12, 4))
    assert not etf.available and etf.score == 0.0
    assert not tools.fundamental_assessment(None, date(2026, 12, 4)).available
    sparse = tools.fundamental_assessment(
        Fundamentals(symbol="X", quote_type="EQUITY", trailing_pe=10), date(2026, 12, 4)
    )
    assert not sparse.available


def test_earnings_window() -> None:
    friday = date(2026, 12, 4)
    assert tools.sessions_until(friday, date(2026, 12, 8)) == 2  # Mon, Tue
    assert tools.sessions_until(friday, date(2026, 12, 1)) is None
    soon = STRONG.model_copy(update={"next_earnings_date": date(2026, 12, 8)})
    result = tools.fundamental_assessment(soon, friday)
    assert result.sessions_to_earnings == 2 and "earnings in 2 sessions" in result.flags


# --- risk -----------------------------------------------------------------------------------


def test_sizing_stops_and_drawdown() -> None:
    p = tools.RISK_PARAMS["moderate"]
    assert tools.vol_target_size(0.10, p) == p.max_position  # calm: full size
    assert tools.vol_target_size(0.30, p) == pytest.approx(p.max_position * 0.5)
    assert tools.vol_target_size(None, p) == p.max_position / 2
    stop, take = tools.atr_stops(100.0, 2.0, 2.5)
    assert (stop, take) == (95.0, 110.0)
    assert tools.atr_stops(100.0, None, 2.5) == (None, None)
    assert tools.max_drawdown(pd.Series([100, 120, 90, 130])) == pytest.approx(-0.25)


# --- decision -------------------------------------------------------------------------------


def vol(regime: str = "normal") -> VolatilityResult:
    return VolatilityResult(
        hv20=0.2,
        hv60=0.2,
        parkinson=None,
        downside_vol=None,
        atr_pct=None,
        percentile_1y=0.5,
        regime=regime,
        garch_model=None,
        summary="",  # type: ignore[arg-type]
    )


def tech(score: float) -> TechnicalResult:
    return TechnicalResult(
        trend="up" if score > 0 else "down",
        score=score,
        last_close=100.0,
        rsi14=50,
        macd_hist=0.1,
        sma50_vs_200=0.1,
        dist_sma_200=0.1,
        bb_pct_b=0.5,
        mom_63=0.1,
        mom_252=0.2,
        rel_strength_63=0.0,
        support=[97.0, 92.0],
        summary="",
    )


def fc(buy: float, sell: float, bt: float | None = 1.0, bh: float | None = 0.5) -> ForecastResult:
    return ForecastResult(
        model_promoted=True,
        probs={"buy": buy, "hold": 1 - buy - sell, "sell": sell},
        backtest_sharpe=bt,
        backtest_bh_sharpe=bh,
        horizon="3M",
        summary="",
    )


def risk(allow_buy: bool = True) -> RiskResult:
    return RiskResult(
        risk_profile="moderate",
        target_vol=0.15,
        vol_used=0.2,
        max_position_pct=0.1,
        position_size_pct=0.075,
        atr_multiple=2.5,
        stop_loss=95.0,
        take_profit=110.0,
        max_drawdown_1y=-0.2,
        downside_p10=-0.1,
        allow_buy=allow_buy,
        vetoes=[] if allow_buy else ["no new buys"],
        summary="",
    )


def decide(**overrides: object) -> object:
    args: dict[str, object] = dict(
        forecast=fc(0.6, 0.1),
        technical=tech(0.8),
        fundamental=None,
        sentiment=SentimentResult(score=0.0, method="none", summary=""),
        volatility=vol(),
        risk=risk(),
        horizon="3M",
        risk_profile="moderate",
        weights={
            "forecast": 0.4,
            "technical": 0.25,
            "fundamental": 0.2,
            "sentiment": 0.05,
            "volatility": 0.1,
        },
        weak_forecast_weight=0.15,
        threshold=0.15,
        confidence_scale=2.0,
    )
    args.update(overrides)
    return tools.decide(**args)  # type: ignore[arg-type]


def test_decide_buy_with_entry_zone_and_size() -> None:
    d = decide()
    assert d.action == "buy"
    assert d.score == pytest.approx(0.4 * 0.5 + 0.25 * 0.8)
    assert d.entry_zone == (97.0, 100.0) and d.position_size_pct == 0.075 and d.stop_loss == 95.0
    assert d.confidence == pytest.approx(0.8)


def test_decide_without_model_or_with_weak_backtest() -> None:
    no_model = decide(forecast=None)
    assert no_model.weights["forecast"] == 0.0 and no_model.components["forecast"] == 0.0
    assert any("No validated signal model" in n for n in no_model.notes)
    weak = decide(forecast=fc(0.6, 0.1, bt=0.2, bh=0.5))
    assert weak.weights["forecast"] == 0.15 and any("does not beat buy-and-hold" in n for n in weak.notes)


def test_decide_veto_volatility_penalty_and_earnings_cap() -> None:
    vetoed = decide(risk=risk(allow_buy=False))
    assert vetoed.action == "hold" and vetoed.position_size_pct == 0.0
    assert any("Risk manager veto" in n for n in vetoed.notes)

    calm, crisis = decide(), decide(volatility=vol("crisis"))
    assert crisis.components["volatility"] == pytest.approx(-0.1) and crisis.score < calm.score

    earnings = FundamentalResult(available=True, score=0.5, sessions_to_earnings=2, summary="")
    capped = decide(fundamental=earnings)
    assert capped.confidence == tools.EARNINGS_CONFIDENCE_CAP

    sell = decide(forecast=fc(0.1, 0.7), technical=tech(-0.9))
    assert sell.action == "sell" and sell.stop_loss is None and sell.entry_zone is None


# --- number verification --------------------------------------------------------------------


def test_verify_numbers() -> None:
    state = {
        "volatility": {"hv20": 0.2314, "regime": "normal"},
        "technical": {"rsi14": 61.27, "close": 1234.5},
    }
    allowed = allowed_numbers(state)
    ok = "HV20 is 0.23 (23.1%), RSI(14) at 61.3, last close $1,234.50 on 2026-12-04; SMA 200 rising."
    assert verify_numbers(ok, allowed) == []
    bad = verify_numbers("RSI is 72.4 and volatility 0.31.", allowed)
    assert len(bad) == 2 and "72.4" in bad[0]
    assert verify_numbers("down -23.1% over 21 sessions", allowed) == []
