"""Agent nodes. Each reads the shared state, calls deterministic tools / Phase 1-4 services,
and writes one typed result. LLM text is optional: every node has a template fallback.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field, field_validator

from app.agents import tools
from app.agents.drafts import draft_issues, draft_score
from app.agents.llm import LLM, coerce_list
from app.agents.relevance import split_headlines
from app.agents.sentiment import Label, average_labels, label_headlines, sentiment_score, to_label
from app.agents.state import AgentState, read
from app.agents.verify import allowed_numbers, verify_labeled_claims, verify_numbers
from app.config import Settings
from app.data.filings import latest_us_filing, us_company_title
from app.data.markets import MarketCode
from app.data.peers import sector_peers
from app.data.service import MarketDataService
from app.features.service import FeatureResult, FeatureService
from app.models.predict import Forecaster
from app.models.registry import ModelNotFoundError
from app.models.volatility_model import garch_forecast
from app.schemas.analysis import (
    AnalysisReport,
    DataSummary,
    Decision,
    ForecastResult,
    FundamentalResult,
    HeadlineSentiment,
    Horizon,
    RiskProfile,
    RiskResult,
    SentimentResult,
    TechnicalResult,
    VolatilityResult,
)
from app.schemas.forecast import GrowthBandOut, VolOutlookOut
from app.schemas.market import Period

log = logging.getLogger(__name__)

ANALYSTS = ("volatility", "technical", "fundamental", "sentiment", "forecast")
Node = Callable[[AgentState], Awaitable[dict[str, Any]]]


# --- helpers --------------------------------------------------------------------------------


class FrameStore:
    """Feature frames for in-flight runs, keyed by DataSummary.prices_ref (keeps state small)."""

    def __init__(self, max_items: int = 64) -> None:
        self._items: OrderedDict[str, FeatureResult] = OrderedDict()
        self.max_items = max_items

    def put(self, key: str, value: FeatureResult) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def get(self, key: str) -> FeatureResult | None:
        return self._items.get(key)


@dataclass
class AgentDeps:
    settings: Settings
    market_data: MarketDataService
    features: FeatureService
    forecaster: Forecaster
    llm: LLM
    frames: FrameStore = field(default_factory=FrameStore)
    sentiment_llms: list[LLM] = field(default_factory=list)  # empty: use `llm`
    report_llms: list[LLM] = field(default_factory=list)  # each drafts, the best is kept; empty: `llm`
    # Earlier model output from the database, so a server without a model can still use it:
    saved_scores: Callable[[str], dict[str, float]] | None = None  # symbol -> {headline: score}
    saved_report: Callable[[str, str, str], dict[str, Any] | None] | None = None  # symbol, horizon, risk


MAX_SUMMARY_AGE_DAYS = 4  # a long weekend


async def from_database(read_saved: Callable[..., Any] | None, *args: str) -> Any:
    """Saved results are a bonus: without a database, or if it fails, the analysis goes on."""
    if read_saved is None:
        return None
    try:
        return await asyncio.to_thread(read_saved, *args)
    except Exception:
        log.exception("could not read saved results for %s", args[0])
        return None


def reusable_summary(
    earlier: dict[str, Any] | None, action: str, as_of: date, allowed: set[float]
) -> str | None:
    """An earlier written summary, if it still describes this signal. It is dated unless every number
    in it also matches today's results."""
    if not earlier or not earlier.get("ai_summary") or earlier["action"] != action:
        return None
    written = date.fromisoformat(earlier["as_of"])
    if not 0 <= (as_of - written).days <= MAX_SUMMARY_AGE_DAYS:
        return None
    text = str(earlier["ai_summary"])
    if written == as_of and not verify_numbers(text, allowed):
        return text
    return f"**Summary from {written:%b} {written.day}, {written.year}:** {text}"


def pct(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def money(symbol: str, x: float | None) -> str:
    return "n/a" if x is None else f"{symbol}{x:,.2f}"


def dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


def compact(model: BaseModel | None, drop: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """Short JSON for prompts: no summaries or long lists (a 3B model degrades with long context)."""
    if model is None:
        return None
    out = model.model_dump(mode="json", exclude={"summary", *drop})
    return {k: _round(v) for k, v in out.items() if v not in (None, [], {})}


def _round(value: Any) -> Any:
    """4 decimals is plenty for a prompt and stops the LLM copying 1341.5999755859375."""
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


# --- node factory ---------------------------------------------------------------------------


def build_nodes(deps: AgentDeps) -> dict[str, Node]:
    s = deps.settings
    period = cast(Period, s.analysis_period)

    async def features_for(state: AgentState) -> FeatureResult:
        data = read(state, "data", DataSummary)
        assert data is not None, "data node must run first"
        hit = deps.frames.get(data.prices_ref)
        if hit is None:  # e.g. a run resumed after a restart
            hit = await deps.features.get_features(data.symbol, period, data.market)
            deps.frames.put(data.prices_ref, hit)
        return hit

    # --- DataAgent ------------------------------------------------------------------------

    async def data(state: AgentState) -> dict[str, Any]:
        market_code = state.get("market")
        market = MarketCode(market_code) if market_code else None
        res = await deps.features.get_features(state["ticker"], period, market)
        t = res.ticker
        warnings = list(res.warnings)
        if not res.quality.is_usable or res.frame.empty:
            msg = f"Data for {t.symbol} failed quality checks: {'; '.join(res.quality.warnings) or 'no rows'}"
            return {"aborted": msg, "errors": [f"data: {msg}"]}
        fundamentals, news = await asyncio.gather(
            deps.market_data.get_fundamentals(t.symbol, t.market),
            deps.market_data.get_news(t.symbol, t.market),
            return_exceptions=True,
        )
        if isinstance(fundamentals, BaseException):
            warnings.append(f"Fundamentals unavailable: {fundamentals}")
            fundamentals = None
        elif fundamentals is None:
            warnings.append("The data provider has no fundamentals for this market.")
        if isinstance(news, BaseException):
            warnings.append(f"News unavailable: {news}")
            news = None
        name = fundamentals.name if fundamentals else None
        if not name and t.market == MarketCode.US:
            name = await asyncio.to_thread(us_company_title, t.symbol, s.data_dir)
        kept_news, dropped = split_headlines(t.symbol, name, news or [])
        if dropped:
            warnings.append(
                f"{len(dropped)} headline(s) did not name this company and were left out of sentiment."
            )
        filing = None
        if t.market == MarketCode.US:
            filing = await asyncio.to_thread(latest_us_filing, t.symbol, s.data_dir)
            if filing is None:
                warnings.append("Latest SEC filing snapshot was unavailable for this run.")
        ref = f"{t.symbol}|{period}|{res.fetched_at.isoformat()}"
        deps.frames.put(ref, res)
        frame = res.frame
        summary = DataSummary(
            ticker=t.base,
            symbol=t.symbol,
            market=t.market,
            currency=t.profile.currency,
            currency_symbol=t.profile.currency_symbol,
            name=name,
            as_of=frame.index[-1].date(),
            last_close=round(float(frame["close"].iloc[-1]), 4),
            rows=len(frame),
            history_sessions=res.sessions or len(frame),
            prices_ref=ref,
            quality=res.quality,
            fundamentals=fundamentals,
            news=kept_news,
            dropped_headlines=dropped,
            filing=filing,
            warnings=warnings,
        )
        return {"data": dump(summary), "warnings": warnings}

    # --- VolatilityAgent ------------------------------------------------------------------

    async def volatility(state: AgentState) -> dict[str, Any]:
        res = await features_for(state)
        f, last = res.frame, res.frame.iloc[-1]
        warnings: list[str] = []
        garch = None
        try:
            garch = await asyncio.to_thread(garch_forecast, f["close"], 21)
        except Exception as exc:
            warnings.append(f"GARCH forecast unavailable: {exc}")
        regime = last.get("vol_regime")
        hv_since = None
        if tools.num(last.get("hv_20")) is None:  # too few sessions for a 20-day window (new listing)
            rets = np.log(f["close"]).diff().dropna()
            if len(rets) >= 4:
                hv_since = round(float(rets.std() * np.sqrt(252)), 4)
        result = VolatilityResult(
            hv20=tools.num(last.get("hv_20")),
            hv60=tools.num(last.get("hv_60")),
            parkinson=tools.num(last.get("parkinson_20")),
            downside_vol=tools.num(last.get("downside_vol_60")),
            atr_pct=tools.num(last.get("atr_pct")),
            percentile_1y=tools.num(last.get("hv_20_pct_1y")),
            regime=regime if isinstance(regime, str) else None,
            garch_model=f"{garch.kind}-garch" if garch else None,
            garch_forecast=[round(v, 4) for v in garch.term_structure[:20]] if garch else [],
            garch_avg_vol_21d=round(garch.average_vol(21), 4) if garch else None,
            hv_since_listing=hv_since,
            volidx_symbol=res.ticker.profile.volatility_index,
            volidx_level=tools.num(last.get("volidx_level")),
            volidx_pct_1y=tools.num(last.get("volidx_pct_1y")),
            summary="",
        )
        parts = [
            f"20-day volatility is {pct(result.hv20)} annualized (60-day {pct(result.hv60)}), "
            f"at the {pct(result.percentile_1y)} percentile of the past year: "
            f"{result.regime or 'unknown'} regime."
        ]
        if result.garch_avg_vol_21d is not None:
            parts.append(
                f"GJR-GARCH expects {pct(result.garch_avg_vol_21d)} average volatility "
                "over the next 21 sessions."
            )
        if result.volidx_level is not None:
            parts.append(
                f"Market volatility index {result.volidx_symbol} is at {result.volidx_level:.2f} "
                f"({pct(result.volidx_pct_1y)} percentile of the year)."
            )
        if hv_since is not None:
            parts = [
                f"Too little history for 20-day volatility; across all {len(f)} sessions it is "
                f"{pct(hv_since)} annualized (rough estimate, recent listing).",
                *parts[1:],
            ]
        result.summary = " ".join(parts)
        return {"volatility": dump(result), "warnings": warnings}

    # --- TechnicalAgent -------------------------------------------------------------------

    async def technical(state: AgentState) -> dict[str, Any]:
        res = await features_for(state)
        data = read(state, "data", DataSummary)
        assert data is not None
        last = res.frame.iloc[-1]
        trend, score, _ = tools.technical_signals(last)
        support, resistance = tools.support_resistance(res.frame)
        g = tools.num
        result = TechnicalResult(
            trend=trend,
            score=score,
            last_close=float(last["close"]),
            rsi14=g(last.get("rsi_14")),
            macd_hist=g(last.get("macd_hist")),
            sma50_vs_200=g(last.get("sma_50_vs_200")),
            dist_sma_200=g(last.get("dist_sma_200")),
            bb_pct_b=g(last.get("bb_pct_b")),
            mom_63=g(last.get("mom_63")),
            mom_252=g(last.get("mom_252")),
            rel_strength_63=g(last.get("rel_strength_63")),
            support=support,
            resistance=resistance,
            summary="",
        )
        cur = data.currency_symbol
        rsi = f"{result.rsi14:.1f}" if result.rsi14 is not None else "n/a"
        text = (
            f"Trend is {trend}: price is {pct(result.dist_sma_200, True)} from its 200-day average and the "
            f"50-day average is {pct(result.sma50_vs_200, True)} from the 200-day. RSI(14) is {rsi}; "
            f"3-month momentum {pct(result.mom_63, True)}. Technical score {score:+.2f}."
        )
        if support:
            text += f" Nearest support {money(cur, support[0])}."
        if resistance:
            text += f" Nearest resistance {money(cur, resistance[0])}."
        result.summary = text
        return {"technical": dump(result)}

    # --- FundamentalAgent -----------------------------------------------------------------

    async def fundamental(state: AgentState) -> dict[str, Any]:
        data = read(state, "data", DataSummary)
        assert data is not None
        peers = []
        sector = data.fundamentals.sector if data.fundamentals else None
        for peer in sector_peers(data.market, data.symbol, sector):
            try:
                got = await deps.market_data.get_fundamentals(peer, data.market)
            except Exception:
                got = None
            if got is not None:
                peers.append(got)
        result = tools.fundamental_assessment(data.fundamentals, data.as_of, peers)
        m = result.metrics
        if result.available:
            bits = [
                f"{label} {pct(m[key])}"
                for key, label in (
                    ("profit_margin", "profit margin"),
                    ("return_on_equity", "ROE"),
                    ("revenue_growth", "revenue growth"),
                    ("earnings_growth", "earnings growth"),
                )
                if key in m
            ]
            if "debt_to_equity" in m:
                bits.append(f"debt/equity {m['debt_to_equity']:.2f}")
            if "trailing_pe" in m:
                bits.append(f"P/E {m['trailing_pe']:.1f}")
            basis = (
                f" versus {result.peer_count} sector peers"
                if result.peer_count
                else " on fixed thresholds, because fewer than three peers had usable figures"
            )
            result.summary = f"Fundamental score {result.score:+.2f}{basis}, from " + ", ".join(bits) + "."
            if result.peer_medians.get("trailing_pe") is not None and "trailing_pe" in m:
                result.summary += (
                    f" Peer median P/E {result.peer_medians['trailing_pe']:.1f}."
                )
        else:
            result.summary = "No fundamental score: " + "; ".join(result.flags) + "."
        if data.filing is not None:
            result.summary += " " + data.filing.summary
        if result.sessions_to_earnings is not None:
            result.summary += (
                f" Next earnings: {result.next_earnings_date} ({result.sessions_to_earnings} sessions)."
            )
        return {"fundamental": dump(result)}

    # --- SentimentAgent -------------------------------------------------------------------

    async def sentiment(state: AgentState) -> dict[str, Any]:
        data = read(state, "data", DataSummary)
        assert data is not None
        headlines = [
            HeadlineSentiment(title=n.title, publisher=n.publisher, published_at=n.published_at, url=n.url)
            for n in data.news
        ]
        dropped = list(data.dropped_headlines)
        drop_note = (
            f" {len(dropped)} other headline(s) did not name the company and were left out."
            if dropped
            else ""
        )
        if not headlines:
            result = SentimentResult(
                score=0.0,
                method="none",
                dropped_headlines=dropped,
                summary="No recent headlines named this company; sentiment not scored." + drop_note,
            )
            return {"sentiment": dump(result)}
        saved = await from_database(deps.saved_scores, data.symbol) or {}
        values: dict[int, float] = {i: saved[h.title] for i, h in enumerate(headlines) if h.title in saved}
        unscored = [h for i, h in enumerate(headlines) if i not in values]
        if not deps.llm.enabled and not values:
            result = SentimentResult(
                score=0.0,
                method="none",
                headlines=headlines,
                dropped_headlines=dropped,
                summary=f"{len(headlines)} company headlines collected; not scored, so they do not affect "
                "the decision." + drop_note,
            )
            return {"sentiment": dump(result)}
        answers: list[list[Label]] = []
        errors: list[str] = []
        models = (deps.sentiment_llms or [deps.llm]) if deps.llm.enabled and unscored else []
        for llm in models:  # one after another: each needs ~2.5 GB of RAM
            labels, error = await label_headlines(
                llm,
                [h.title for h in unscored],
                f"{data.symbol} stock",
                {"symbol": data.symbol, "name": data.name},
            )
            if labels is None:
                errors.append(error or f"sentiment: no labels from {llm.name}")
            else:
                answers.append(labels)
        if answers:
            rest = [i for i in range(len(headlines)) if i not in values]
            values |= dict(zip(rest, average_labels(answers), strict=True))
        if not values:
            result = SentimentResult(
                score=0.0,
                method="none",
                headlines=headlines,
                dropped_headlines=dropped,
                summary=f"{len(headlines)} company headlines collected; they could not be scored, "
                "so sentiment is neutral." + drop_note,
            )
            return {"sentiment": dump(result), "errors": errors}
        for i, value in values.items():
            headlines[i].label = to_label(value)
        score = sentiment_score(
            list(values.values()), [headlines[i].published_at for i in values], data.as_of
        )
        missing = len(headlines) - len(values)
        result = SentimentResult(
            score=score,
            method="llm",
            headlines=headlines,
            dropped_headlines=dropped,
            summary=f"Of {len(values)} scored headlines, {sum(v > 0 for v in values.values())} read positive "
            f"and {sum(v < 0 for v in values.values())} negative. Newer headlines count more: sentiment "
            f"score {score:+.2f}."
            + (f" Headlines not scored yet: {missing}." if missing else "")
            + drop_note,
        )
        return {"sentiment": dump(result), "errors": errors}

    # --- ForecastAgent --------------------------------------------------------------------

    async def forecast(state: AgentState) -> dict[str, Any]:
        data = read(state, "data", DataSummary)
        assert data is not None
        horizon = cast(Horizon, state["horizon"])
        fc = await deps.forecaster.forecast(data.symbol, data.market)
        growth = [GrowthBandOut(**vars(b)) for b in fc.growth]
        band = next((b for b in growth if b.label == horizon), None)
        bt: dict[str, Any] = {}
        brier = None
        if fc.signal is not None:
            try:
                metrics = deps.forecaster.registry.record(data.market, "signal", fc.signal.model_version)[
                    "metrics"
                ]
                bt = metrics.get("backtest") or {}
                brier = tools.num(metrics.get("brier_skill"))
            except ModelNotFoundError:
                pass
        result = ForecastResult(
            model_promoted=fc.signal is not None,
            probs={k: round(v, 4) for k, v in fc.signal.probs.items()} if fc.signal else None,
            signal_horizon_days=fc.signal.horizon_days if fc.signal else None,
            model_version=fc.signal.model_version if fc.signal else None,
            oos_brier_skill=brier,
            backtest_sharpe=tools.num(bt.get("ml_sharpe_mean")),
            backtest_bh_sharpe=tools.num(bt.get("bh_sharpe_mean")),
            growth=growth,
            horizon=horizon,
            p10=round(band.p10, 4) if band else None,
            p50=round(band.p50, 4) if band else None,
            p90=round(band.p90, 4) if band else None,
            cagr_p50=round(band.cagr_p50, 4) if band else None,
            hmm_regime=fc.regime,
            hmm_probs={k: round(v, 4) for k, v in fc.regime_probs.items()} if fc.regime_probs else None,
            vol_outlook=VolOutlookOut(**vars(fc.vol_outlook)) if fc.vol_outlook else None,
            warnings=fc.warnings,
            summary="",
        )
        parts = []
        if result.probs:
            p = result.probs
            parts.append(
                f"Signal model {result.model_version}: P(buy) {p.get('buy', 0):.2f}, "
                f"P(hold) {p.get('hold', 0):.2f}, "
                f"P(sell) {p.get('sell', 0):.2f} over {result.signal_horizon_days} sessions."
            )
        else:
            parts.append("No validated buy/sell model for this market, so no model probabilities.")
        if band:
            parts.append(
                f"{horizon} return range (10th/50th/90th percentile): {pct(result.p10, True)} / "
                f"{pct(result.p50, True)} / {pct(result.p90, True)} ({band.method})."
            )
        if result.hmm_regime:
            parts.append(f"HMM market regime: {result.hmm_regime}.")
        vo = result.vol_outlook
        if vo is not None:
            track = (
                f"; at this confidence the model was right {pct(vo.historical_accuracy)} of the time "
                "out of sample"
                if vo.historical_accuracy is not None
                else ""
            )
            chance = vo.p_rise if vo.direction == "rise" else 1 - vo.p_rise
            verb = "rises" if vo.direction == "rise" else "eases"
            parts.append(
                f"Volatility outlook: {pct(chance)} chance volatility {verb} over the next "
                f"{vo.horizon_days} sessions{track}."
            )
        result.summary = " ".join(parts)
        return {"forecast": dump(result)}

    # --- RiskManager ----------------------------------------------------------------------

    async def risk(state: AgentState) -> dict[str, Any]:
        data = read(state, "data", DataSummary)
        assert data is not None
        vol = read(state, "volatility", VolatilityResult)
        fund = read(state, "fundamental", FundamentalResult)
        fc = read(state, "forecast", ForecastResult)
        res = await features_for(state)
        profile = cast(RiskProfile, state["risk_profile"])
        params = tools.RISK_PARAMS[profile]
        close = float(res.frame["close"].iloc[-1])
        candidates = [
            v for v in ((vol.hv20, vol.garch_avg_vol_21d, vol.hv_since_listing) if vol else ()) if v
        ]
        vol_used = max(candidates) if candidates else None  # the more cautious estimate
        size = tools.vol_target_size(vol_used, params)
        stop, take = tools.atr_stops(close, tools.num(res.frame["atr_14"].iloc[-1]), params.atr_multiple)
        vetoes: list[str] = []
        warnings: list[str] = []
        regime = vol.regime if vol else None
        if vol_used is None:
            warnings.append("Volatility unknown: position size halved.")
        if regime == "crisis" and profile == "conservative":
            vetoes.append("crisis volatility regime with a conservative profile: no new buys")
        elif regime == "crisis" or (regime == "high" and profile == "conservative"):
            size /= 2
            warnings.append(f"{regime} volatility regime: position size halved.")
        vo = fc.vol_outlook if fc else None
        if vo is not None and (vo.historical_accuracy or 0) >= tools.VOL_OUTLOOK_MIN_ACCURACY:
            if vo.p_rise >= tools.VOL_OUTLOOK_ACT_PROB:
                size *= tools.VOL_OUTLOOK_SIZE_FACTOR
                warnings.append(
                    f"Volatility likely to rise over the next {vo.horizon_days} sessions "
                    f"(P = {vo.p_rise:.2f}; right {pct(vo.historical_accuracy)} of the time at this "
                    f"confidence): position size reduced to {tools.VOL_OUTLOOK_SIZE_FACTOR} of normal."
                )
            elif vo.p_rise <= 1 - tools.VOL_OUTLOOK_ACT_PROB:
                warnings.append(
                    f"Volatility likely to ease over the next {vo.horizon_days} sessions "
                    f"(P(rise) = {vo.p_rise:.2f}; right {pct(vo.historical_accuracy)} of the time at this "
                    "confidence)."
                )
        if (
            fund
            and fund.sessions_to_earnings is not None
            and fund.sessions_to_earnings <= tools.EARNINGS_WINDOW_SESSIONS
        ):
            warnings.append(
                f"Earnings in {fund.sessions_to_earnings} sessions: expect a gap risk around the report."
            )
        recent = res.frame.index[-20] if len(res.frame) >= 20 else res.frame.index[0]
        if any(pd.Timestamp(s.date) >= recent for s in data.quality.suspect_returns):
            warnings.append("Recent price moves were flagged as possible bad ticks: verify before acting.")
        result = RiskResult(
            risk_profile=profile,
            target_vol=params.target_vol,
            vol_used=round(vol_used, 4) if vol_used else None,
            max_position_pct=params.max_position,
            position_size_pct=round(size, 4),
            atr_multiple=params.atr_multiple,
            stop_loss=stop,
            take_profit=take,
            max_drawdown_1y=tools.max_drawdown(res.frame["close"].iloc[-252:]),
            downside_p10=fc.p10 if fc else None,
            allow_buy=not vetoes,
            vetoes=vetoes,
            warnings=warnings,
            summary="",
        )
        cur = data.currency_symbol
        text = (
            f"For a {profile} profile (target volatility {pct(params.target_vol)}), size at most "
            f"{pct(result.position_size_pct)} of the portfolio. ATR stop {money(cur, stop)}, take-profit "
            f"{money(cur, take)}. Worst drawdown over the past year {pct(result.max_drawdown_1y)}."
        )
        if result.downside_p10 is not None:
            text += f" 10th-percentile return over the horizon {pct(result.downside_p10, True)}."
        result.summary = " ".join([text, *vetoes, *warnings]).strip()
        return {"risk": dump(result)}

    # --- DecisionAgent --------------------------------------------------------------------

    class Rationale(BaseModel):
        points: list[str] = Field(description="3 to 5 short bullet points, each citing the field it uses")

        @field_validator("points", mode="before")
        @classmethod
        def _points(cls, v: Any) -> Any:
            return coerce_list(v)

        @field_validator("points")
        @classmethod
        def _substantive(cls, v: list[str]) -> list[str]:
            # a 3B model sometimes answers with a bare field name ("technical"); that explains nothing
            kept = [p.strip() for p in v if len(p.split()) >= 4]
            if not kept:
                raise ValueError("each point must be a full sentence explaining the decision")
            return kept

    def template_rationale(d: Decision, state: AgentState) -> list[str]:
        tech = read(state, "technical", TechnicalResult)
        fc = read(state, "forecast", ForecastResult)
        fund = read(state, "fundamental", FundamentalResult)
        vol = read(state, "volatility", VolatilityResult)
        news = read(state, "sentiment", SentimentResult)
        c = d.components
        points = [
            f"Composite score {d.score:+.3f} against thresholds of {d.threshold:+.2f} / "
            f"{-d.threshold:+.2f} gives {d.action}."
        ]
        if fc and fc.probs:
            points.append(
                f"Forecast model: P(buy) {fc.probs.get('buy', 0):.2f} vs. "
                f"P(sell) {fc.probs.get('sell', 0):.2f}, "
                f"contribution {c['forecast']:+.3f}."
            )
        if tech:
            points.append(
                f"Technicals: {tech.trend} trend, technical score {tech.score:+.2f}, "
                f"contribution {c['technical']:+.3f}."
            )
        if fund and fund.available:
            points.append(f"Fundamentals: score {fund.score:+.2f}, contribution {c['fundamental']:+.3f}.")
        if news and news.method != "none":
            points.append(f"News sentiment: score {news.score:+.2f}, contribution {c['sentiment']:+.3f}.")
        if vol and vol.regime:
            points.append(f"Volatility: {vol.regime} regime, contribution {c['volatility']:+.3f}.")
        return points + d.notes

    def ranked_drivers(d: Decision | None) -> list[str]:
        """Sorted here because small models often name the wrong component as the biggest."""
        items = sorted(d.components.items(), key=lambda kv: -abs(kv[1])) if d else []
        return [f"{k} {v:+.4f} ({'supports buying' if v > 0 else 'against buying'})" for k, v in items if v]

    def prompt_facts(state: AgentState) -> dict[str, Any]:
        d = read(state, "decision", Decision)
        forecast = compact(read(state, "forecast", ForecastResult), ("growth", "warnings", "hmm_probs"))
        if isinstance(forecast, dict) and (outlook := forecast.get("vol_outlook")):
            # both sides spelled out: models otherwise call p_rise the chance of easing
            forecast["vol_outlook"] = {**outlook, "p_ease": round(1 - outlook["p_rise"], 4)}
        return {
            "decision": compact(d, ("rationale", "rationale_source")),
            "drivers_largest_first": ranked_drivers(d),
            "volatility": compact(read(state, "volatility", VolatilityResult), ("garch_forecast",)),
            "technical": compact(read(state, "technical", TechnicalResult)),
            "fundamental": compact(read(state, "fundamental", FundamentalResult)),
            "sentiment": compact(read(state, "sentiment", SentimentResult), ("headlines",)),
            "forecast": forecast,
            "risk": compact(read(state, "risk", RiskResult)),
        }

    async def decision(state: AgentState) -> dict[str, Any]:
        critique = state.get("critique") or []
        revisions = state.get("revisions", 0) + (1 if critique else 0)
        d = tools.decide(
            forecast=read(state, "forecast", ForecastResult),
            technical=read(state, "technical", TechnicalResult),
            fundamental=read(state, "fundamental", FundamentalResult),
            sentiment=read(state, "sentiment", SentimentResult),
            volatility=read(state, "volatility", VolatilityResult),
            risk=read(state, "risk", RiskResult) or _no_risk(state),
            horizon=cast(Horizon, state["horizon"]),
            risk_profile=cast(RiskProfile, state["risk_profile"]),
            weights=s.decision_weights,
            weak_forecast_weight=s.decision_weight_forecast_weak,
            threshold=s.decision_threshold,
            confidence_scale=s.decision_confidence_scale,
            history_sessions=(read(state, "data", DataSummary) or _no_data()).history_sessions or None,
        )
        errors: list[str] = []
        d.rationale, d.rationale_source = template_rationale(d, state), "template"
        if deps.llm.enabled:
            facts = prompt_facts({**state, "decision": dump(d)})
            fix = (
                f" Your previous draft had these problems; fix them: {'; '.join(critique)}."
                if critique
                else ""
            )
            out, error = await deps.llm.structured(
                Rationale,
                "decision analyst",
                f"The action ({d.action}) and confidence ({d.confidence}) are fixed by the composite "
                "score. Do not change them. Write 3 to 5 short bullet points in plain language: what "
                "supports the view, what argues against it, and the main risk. Follow "
                "drivers_largest_first. Write percentages as 27.6%, not 0.276. Do not use internal "
                f"field names.{fix}",
                facts,
            )
            if out is not None and out.points:
                d.rationale, d.rationale_source = [p.strip() for p in out.points if p.strip()], "llm"
            elif error:
                errors.append(error)
        return {"decision": dump(d), "revisions": revisions, "critique": [], "errors": errors}

    def _no_data() -> DataSummary:
        raise AssertionError("data node must run first")

    def _no_risk(state: AgentState) -> RiskResult:
        profile = cast(RiskProfile, state["risk_profile"])
        p = tools.RISK_PARAMS[profile]
        return RiskResult(
            risk_profile=profile,
            target_vol=p.target_vol,
            vol_used=None,
            max_position_pct=p.max_position,
            position_size_pct=0.0,
            atr_multiple=p.atr_multiple,
            stop_loss=None,
            take_profit=None,
            max_drawdown_1y=None,
            downside_p10=None,
            allow_buy=False,
            vetoes=["risk check unavailable"],
            summary="",
        )

    # --- Critic ---------------------------------------------------------------------------

    def state_numbers(state: AgentState) -> set[float]:
        keys = ("data", "volatility", "technical", "fundamental", "sentiment", "forecast", "risk")
        sources: list[Any] = [state.get(k) for k in keys]
        d = read(state, "decision", Decision)
        if d is not None:
            sources.append(d.model_dump(mode="json", exclude={"rationale"}))
        # The model sees rounded values, and rounding those again can differ in the last digit.
        return allowed_numbers(*sources, prompt_facts(state))

    async def critic(state: AgentState) -> dict[str, Any]:
        d = read(state, "decision", Decision)
        assert d is not None
        if d.rationale_source == "template":
            return {"critique": []}
        text = "\n".join(d.rationale)
        issues = [*verify_numbers(text, state_numbers(state)), *verify_labeled_claims(text, state)]
        if not issues:
            return {
                "critique": [],
                "critique_log": [f"revision {state.get('revisions', 0)}: numbers verified"],
            }
        log_entry = [f"revision {state.get('revisions', 0)}: " + "; ".join(issues)]
        if state.get("revisions", 0) < s.agent_max_revisions:
            return {"critique": issues, "critique_log": log_entry}
        d.rationale, d.rationale_source = template_rationale(d, state), "template"
        return {
            "decision": dump(d),
            "critique": [],
            "critique_log": log_entry,
            "errors": [
                f"critic: LLM rationale still had unverified numbers after "
                f"{s.agent_max_revisions} revisions; used the template"
            ],
        }

    # --- ReportAgent ----------------------------------------------------------------------

    class Narrative(BaseModel):
        intro: str = Field(description="60 to 120 words of plain prose")

    def template_narrative(state: AgentState, d: Decision, data: DataSummary) -> tuple[str, str]:
        name = data.name or data.symbol
        headline = f"{name}: {d.action.upper()} for {d.horizon} ({d.confidence * 100:.0f}% confidence)"
        supports = [f"- {k} contribution {v:+.3f}" for k, v in d.components.items() if v > 0]
        against = [f"- {k} contribution {v:+.3f}" for k, v in d.components.items() if v < 0]
        fundamental = state.get("fundamental") or {}
        if not fundamental.get("available"):
            against.append("- Fundamentals were unavailable, so they do not support this view.")
        metrics = fundamental.get("metrics") or {}
        medians = fundamental.get("peer_medians") or {}
        for metric, label, higher_better in (
            ("profit_margin", "Profit margin", True),
            ("revenue_growth", "Revenue growth", True),
            ("earnings_growth", "Earnings growth", True),
            ("trailing_pe", "P/E", False),
            ("debt_to_equity", "Debt/equity", False),
        ):
            value, median = metrics.get(metric), medians.get(metric)
            if not isinstance(value, (int, float)) or not isinstance(median, (int, float)):
                continue
            worse = value < median if higher_better else value > median
            if worse:
                against.append(f"- {label} is worse than the sector peer median.")
        change = [
            f"- The composite score is {d.score:+.3f}. A buy needs a score above {d.threshold:+.2f}; "
            f"a sell needs a score below {-d.threshold:+.2f}."
        ]
        if d.notes:
            change.extend(f"- {note}" for note in d.notes)
        sections = [
            "### What supports this view",
            "\n".join(supports) or "- No input currently supports a buy.",
            "### What argues against it",
            "\n".join(against) or "- No input currently argues against the view.",
            "### What would change the call",
            "\n".join(change),
            "### Decision notes",
            "\n".join(f"- {p}" for p in d.rationale),
        ]
        for key, title in (
            ("volatility", "Volatility"),
            ("technical", "Technicals"),
            ("fundamental", "Fundamentals"),
            ("sentiment", "News sentiment"),
            ("forecast", "Forecast and volatility outlook"),
            ("risk", "Risk"),
        ):
            raw: Any = state.get(key)
            if raw and raw.get("summary"):
                sections += [f"### {title}", raw["summary"]]
        if data.filing is not None:
            sections += ["### Latest filing", f"{data.filing.summary} {data.filing.url}"]
        if data.dropped_headlines:
            sections += [
                "### Headlines left out",
                "These headlines did not name the company: " + "; ".join(data.dropped_headlines[:8]),
            ]
        return headline, "\n\n".join(sections)

    async def report(state: AgentState) -> dict[str, Any]:
        data = read(state, "data", DataSummary)
        d = read(state, "decision", Decision)
        risk_result = read(state, "risk", RiskResult)
        assert data is not None and d is not None
        errors: list[str] = []
        headline, body = template_narrative(state, d, data)
        source: Literal["llm", "template"] = "template"
        summary: str | None = None
        writer = deps.llm.name
        if not deps.llm.enabled:
            settings_key = (data.symbol, state["horizon"], state["risk_profile"])
            earlier = await from_database(deps.saved_report, *settings_key)
            summary = reusable_summary(earlier, d.action, data.as_of, state_numbers(state))
            if summary:
                body = f"{summary}\n\n{body}"
        else:
            facts, allowed = prompt_facts(state), state_numbers(state)
            drivers = sorted((k for k, v in d.components.items() if v), key=lambda k: -abs(d.components[k]))
            outlook = bool((state.get("forecast") or {}).get("vol_outlook"))
            drafts: list[tuple[int, str, str]] = []  # score, model, text
            for llm in deps.report_llms or [deps.llm]:
                issues: list[str] = []
                for _ in range(2):  # a rejected draft goes back once with its problems
                    fix = f" Your previous draft had these problems; fix them: {'; '.join(issues)}."
                    out, error = await llm.structured(
                        Narrative,
                        "report writer",
                        f"Write the opening paragraph of a research note on {data.name or data.symbol}. Say "
                        f"that the agents' composite signal is {d.action}, give the two or three biggest "
                        "reasons from drivers_largest_first and the main risk from risk. Describe the "
                        "signal; do not tell the reader what to do. Write percentages as 27.6%, not 0.276, "
                        "and use no internal field names. Detailed sections follow your paragraph, so be "
                        f"brief.{fix if issues else ''}",
                        facts,
                    )
                    if out is None:
                        break
                    issues = [
                        *draft_issues(out.intro, allowed, outlook),
                        *verify_labeled_claims(out.intro, state),
                    ]
                    if not issues:
                        break
                if out is None:
                    errors += [error] if error else []
                elif issues:
                    errors.append(f"report: draft by {llm.name} rejected ({'; '.join(issues[:3])})")
                else:
                    text = out.intro.strip()
                    drafts.append((draft_score(text, d.action, drivers), llm.name, text))
            if drafts:
                # The written intro goes on top; the template sections keep every detail. The headline
                # stays the deterministic template (small models phrase it as advice).
                _, writer, summary = max(drafts, key=lambda draft: draft[0])
                source = "llm"
                body = f"{summary}\n\n{body}"
                log.info("%s: %s wrote the summary; scores %s", data.symbol, writer,
                         {name: score for score, name, _ in drafts})  # fmt: skip
        all_warnings = list(
            dict.fromkeys([*state.get("warnings", []), *(risk_result.warnings if risk_result else [])])
        )
        result = AnalysisReport(
            ticker=data.ticker,
            symbol=data.symbol,
            market=data.market,
            currency=data.currency,
            currency_symbol=data.currency_symbol,
            name=data.name,
            as_of=data.as_of,
            horizon=d.horizon,
            risk_profile=cast(RiskProfile, state["risk_profile"]),
            action=d.action,
            confidence=d.confidence,
            score=d.score,
            headline=headline,
            narrative=body,
            narrative_source=source,
            ai_summary=summary,
            data=data,
            volatility=read(state, "volatility", VolatilityResult),
            technical=read(state, "technical", TechnicalResult),
            fundamental=read(state, "fundamental", FundamentalResult),
            sentiment=read(state, "sentiment", SentimentResult),
            forecast=read(state, "forecast", ForecastResult),
            risk=risk_result or _no_risk(state),
            decision=d,
            critique=state.get("critique_log", []),
            revisions=state.get("revisions", 0),
            llm=writer,
            warnings=all_warnings,
            errors=[*state.get("errors", []), *errors],
        )
        return {"report": dump(result), "errors": errors}

    nodes: dict[str, Node] = {
        "data": data,
        "volatility": volatility,
        "technical": technical,
        "fundamental": fundamental,
        "sentiment": sentiment,
        "forecast": forecast,
        "risk": risk,
        "decision": decision,
        "critic": critic,
        "report": report,
    }
    return {name: instrument(name, fn) for name, fn in nodes.items()}


def instrument(name: str, fn: Node) -> Node:
    """Emit node_started / node_finished events; a failing analyst becomes an error, not a crash."""

    async def wrapped(state: AgentState) -> dict[str, Any]:
        writer = get_stream_writer()
        writer({"type": "node_started", "node": name})
        started = time.perf_counter()
        try:
            out = await fn(state)
        except Exception as exc:
            log.exception("agent node %s failed", name)
            message = f"{name}: {type(exc).__name__}: {exc}"
            if name == "data":
                out = {"aborted": message, "errors": [message]}
            elif name in ANALYSTS:
                out = {"errors": [message]}
            else:
                writer({"type": "node_failed", "node": name, "error": message})
                raise
        payload = {k: v for k, v in out.items() if k not in ("warnings",)}
        writer(
            {
                "type": "node_finished",
                "node": name,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "update": payload,
            }
        )
        return out

    return wrapped
