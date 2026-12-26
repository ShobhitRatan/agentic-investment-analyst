"""Typed results written by each agent, plus the analysis API request/response models.

Agents store these in the LangGraph state as JSON-compatible dicts (``model_dump(mode="json")``)
so checkpoints stay serializable; read them back with ``Model.model_validate``.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.data.markets import MarketCode
from app.schemas.forecast import GrowthBandOut, VolOutlookOut
from app.schemas.fundamentals import Fundamentals, NewsItem
from app.schemas.market import DataQualityReport

Horizon = Literal["1M", "3M", "12M"]
RiskProfile = Literal["conservative", "moderate", "aggressive"]
Action = Literal["buy", "hold", "sell"]
Trend = Literal["up", "down", "sideways"]
VolRegime = Literal["low", "normal", "high", "crisis"]
TextSource = Literal["llm", "template"]

ANALYSIS_DISCLAIMER = (
    "Automated research output for education only. Not investment advice and not a "
    "recommendation to buy or sell any security. Models can be wrong; past performance does "
    "not predict future results. Do your own research or consult a licensed advisor."
)


class FilingSnapshot(BaseModel):
    form: str
    filed: date
    url: str
    facts: dict[str, float] = Field(default_factory=dict)
    summary: str


class DataSummary(BaseModel):
    ticker: str
    symbol: str
    market: MarketCode
    currency: str
    currency_symbol: str
    name: str | None = None
    as_of: date
    last_close: float
    rows: int
    history_sessions: int = 0  # full daily history available (a recent listing has few)
    prices_ref: str  # key into the run's frame store, not the DataFrame itself
    quality: DataQualityReport
    fundamentals: Fundamentals | None = None
    news: list[NewsItem] = Field(default_factory=list)
    dropped_headlines: list[str] = Field(default_factory=list)
    filing: FilingSnapshot | None = None
    warnings: list[str] = Field(default_factory=list)


class VolatilityResult(BaseModel):
    hv20: float | None
    hv60: float | None
    parkinson: float | None
    downside_vol: float | None
    atr_pct: float | None
    percentile_1y: float | None  # where hv20 sits within the last year (0..1)
    regime: VolRegime | None
    garch_model: str | None
    garch_forecast: list[float] = Field(default_factory=list)  # annualized vol, days 1..20
    garch_avg_vol_21d: float | None = None
    hv_since_listing: float | None = None  # annualized, all available days; set when hv20 is missing
    volidx_symbol: str | None = None
    volidx_level: float | None = None
    volidx_pct_1y: float | None = None
    summary: str


class TechnicalResult(BaseModel):
    trend: Trend
    score: float  # -1..1
    last_close: float
    rsi14: float | None
    macd_hist: float | None
    sma50_vs_200: float | None
    dist_sma_200: float | None
    bb_pct_b: float | None
    mom_63: float | None
    mom_252: float | None
    rel_strength_63: float | None
    support: list[float] = Field(default_factory=list)  # nearest first
    resistance: list[float] = Field(default_factory=list)
    summary: str


class FundamentalResult(BaseModel):
    available: bool
    score: float  # -1..1; sector peers when at least three peers have the metric
    metrics: dict[str, float] = Field(default_factory=dict)
    peer_count: int = 0
    peer_medians: dict[str, float] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    next_earnings_date: date | None = None
    sessions_to_earnings: int | None = None
    summary: str


class HeadlineSentiment(BaseModel):
    title: str
    publisher: str | None = None
    published_at: datetime | None = None
    url: str | None = None
    label: Literal["positive", "negative", "neutral"] | None = None


class SentimentResult(BaseModel):
    score: float  # -1..1
    method: Literal["llm", "none"]
    headlines: list[HeadlineSentiment] = Field(default_factory=list)
    dropped_headlines: list[str] = Field(default_factory=list)
    summary: str


class ForecastResult(BaseModel):
    model_promoted: bool
    probs: dict[str, float] | None  # sell / hold / buy; None without a validated model
    signal_horizon_days: int | None = None
    model_version: str | None = None
    oos_brier_skill: float | None = None
    backtest_sharpe: float | None = None  # ML strategy, out of sample, net of costs
    backtest_bh_sharpe: float | None = None  # buy-and-hold over the same dates
    growth: list[GrowthBandOut] = Field(default_factory=list)
    horizon: Horizon
    p10: float | None = None  # simple return over `horizon`
    p50: float | None = None
    p90: float | None = None
    cagr_p50: float | None = None
    hmm_regime: str | None = None
    hmm_probs: dict[str, float] | None = None
    vol_outlook: VolOutlookOut | None = None
    warnings: list[str] = Field(default_factory=list)
    summary: str


class RiskResult(BaseModel):
    risk_profile: RiskProfile
    target_vol: float
    vol_used: float | None
    max_position_pct: float
    position_size_pct: float  # suggested share of the portfolio (0..1)
    atr_multiple: float
    stop_loss: float | None
    take_profit: float | None
    max_drawdown_1y: float | None  # historical, from the last year of closes
    downside_p10: float | None  # 10th-percentile return over the horizon
    allow_buy: bool
    vetoes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    summary: str


class Decision(BaseModel):
    action: Action
    score: float
    threshold: float
    components: dict[str, float]  # weighted contribution of each input to `score`
    weights: dict[str, float]
    confidence: float  # 0..1
    entry_zone: tuple[float, float] | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    position_size_pct: float = 0.0
    horizon: Horizon
    notes: list[str] = Field(default_factory=list)  # weight changes, caps, vetoes
    rationale: list[str] = Field(default_factory=list)
    rationale_source: TextSource = "template"


class AnalysisReport(BaseModel):
    ticker: str
    symbol: str
    market: MarketCode
    currency: str
    currency_symbol: str
    name: str | None
    as_of: date
    horizon: Horizon
    risk_profile: RiskProfile
    action: Action
    confidence: float
    score: float
    headline: str
    narrative: str  # markdown
    narrative_source: TextSource
    ai_summary: str | None = None  # the opening paragraph, when a model wrote it
    data: DataSummary
    volatility: VolatilityResult | None
    technical: TechnicalResult | None
    fundamental: FundamentalResult | None
    sentiment: SentimentResult | None
    forecast: ForecastResult | None
    risk: RiskResult
    decision: Decision
    critique: list[str] = Field(default_factory=list)
    revisions: int = 0
    llm: str  # model used for text, or "none"
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    disclaimer: str = ANALYSIS_DISCLAIMER


# --- API ------------------------------------------------------------------------------------


class AnalysisRequest(BaseModel):
    tickers: list[str] = Field(min_length=1, max_length=25, examples=[["AAPL", "RELIANCE.NS"]])
    horizon: Horizon = "3M"
    risk_profile: RiskProfile = "moderate"
    market: MarketCode | None = None  # for bare symbols, e.g. TCS + IN -> TCS.NS


RunStatus = Literal["queued", "running", "completed", "failed"]


class AnalysisStarted(BaseModel):
    run_id: str
    status: RunStatus
    tickers: list[str]
    stream_url: str
    result_url: str


class RankedTicker(BaseModel):
    rank: int
    symbol: str
    action: Action
    score: float
    confidence: float
    position_size_pct: float


class PortfolioSummary(BaseModel):
    ranking: list[RankedTicker]
    correlation: dict[str, dict[str, float]] | None = None  # 1y daily returns
    notes: list[str] = Field(default_factory=list)


class AnalysisRunOut(BaseModel):
    run_id: str
    status: RunStatus
    created_at: datetime
    finished_at: datetime | None
    horizon: Horizon
    risk_profile: RiskProfile
    tickers: list[str]
    reports: dict[str, AnalysisReport]
    errors: dict[str, str]
    portfolio: PortfolioSummary | None
    disclaimer: str = ANALYSIS_DISCLAIMER


class LatestReport(BaseModel):
    run_id: str
    analyzed_at: datetime
    report: AnalysisReport


class LatestReportsOut(BaseModel):
    """Newest stored report per ticker, merged across runs (single-ticker runs update one entry)."""

    reports: dict[str, LatestReport]  # keyed by resolved symbol, e.g. "ASTRAMICRO.NS"
    # requested ticker -> resolved symbol (bare Indian symbols resolve to NSE: TCS -> TCS.NS),
    # so clients can find the report for exactly what the user typed
    symbols: dict[str, str]
    missing: list[str]  # requested tickers never analyzed
    portfolio: PortfolioSummary | None  # ranking + correlation over the latest reports
    disclaimer: str = ANALYSIS_DISCLAIMER


class AgentEvent(BaseModel):
    seq: int
    run_id: str
    type: str  # run_started, node_started, node_finished, ticker_finished, ticker_failed, portfolio, final
    ticker: str | None = None
    node: str | None = None
    ts: datetime
    payload: dict[str, Any] = Field(default_factory=dict)
