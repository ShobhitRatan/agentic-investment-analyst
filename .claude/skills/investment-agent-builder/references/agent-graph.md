# Agent graph specification (LangGraph)

## Shared state (`app/agents/state.py`)

```python
from typing import Annotated, Literal, TypedDict
import operator
from pydantic import BaseModel

class DataBundle(BaseModel):
    ticker: str
    market: Literal["US", "IN"]
    currency: Literal["USD", "INR"]
    prices_ref: str            # cache key, not the DataFrame itself (keep state serializable)
    fundamentals: dict
    quality: "DataQualityReport"

class VolatilityResult(BaseModel):
    hv20: float; hv60: float; parkinson: float; atr_pct: float
    garch_forecast: list[float]          # annualized vol, days 1..20
    regime: Literal["low", "normal", "high", "crisis"]
    percentile_1y: float                 # where current vol sits vs. last year
    summary: str

class TechnicalResult(BaseModel):
    trend: Literal["up", "down", "sideways"]
    rsi14: float; macd_hist: float; sma50_vs_200: float; bb_pct_b: float
    support: list[float]; resistance: list[float]
    summary: str

class FundamentalResult(BaseModel):
    score: float                         # -1..1, vs. sector
    metrics: dict[str, float]
    flags: list[str]                     # e.g. "negative FCF", "earnings in 5 days"
    summary: str

class SentimentResult(BaseModel):
    score: float                         # -1..1
    headlines: list[dict]
    summary: str

class ForecastResult(BaseModel):
    probs: dict[Literal["buy", "hold", "sell"], float]
    growth: dict[str, tuple[float, float, float]]   # horizon -> (p10, p50, p90) return
    cagr_p50: float
    model_version: str
    backtest_sharpe: float

class RiskResult(BaseModel):
    position_size_pct: float             # vol-targeted
    stop_loss: float; take_profit: float
    max_drawdown_est: float
    warnings: list[str]

class Decision(BaseModel):
    action: Literal["buy", "hold", "sell"]
    confidence: float                    # 0..1
    entry_zone: tuple[float, float] | None
    rationale: list[str]                 # each item cites a state field
    horizon: str

class AgentState(TypedDict, total=False):
    ticker: str
    horizon: Literal["1M", "3M", "12M"]
    risk_profile: Literal["conservative", "moderate", "aggressive"]
    data: DataBundle
    volatility: VolatilityResult
    technical: TechnicalResult
    fundamental: FundamentalResult
    sentiment: SentimentResult
    forecast: ForecastResult
    risk: RiskResult
    decision: Decision
    critique: list[str]
    revisions: int
    report: "AnalysisReport"
    events: Annotated[list[dict], operator.add]   # appended by every node for the UI timeline
    errors: Annotated[list[str], operator.add]
```

## Nodes

> As built (Phase 5): analyst summaries are deterministic templates, not LLM text; the Critic is
> deterministic only; the SentimentAgent uses the LLM to label headlines and scores 0 without one.
> See SKILL.md §4, Phase 5, for the reasons.

| Node | Tools it calls | LLM? | Output |
|---|---|---|---|
| **DataAgent** | `resolve_market`, `fetch_history`, `fetch_fundamentals`, `fetch_news`, `fetch_benchmark(profile)` (US: `^GSPC` + `^VIX`; India: `^NSEI` + `^INDIAVIX`) | No | `data`; aborts the graph with an error event if quality report is fatal |
| **VolatilityAgent** | `compute_realized_vol`, `garch_forecast`, `vol_regime` | Summary only | `volatility` |
| **TechnicalAgent** | `compute_indicators`, `support_resistance` | Summary only | `technical` |
| **FundamentalAgent** | `fundamental_score`, `sector_compare`, `upcoming_events` | Summary + flags | `fundamental` |
| **SentimentAgent** | `fetch_news` → LLM classifies headline sentiment (or FinBERT on CPU if available) | Yes | `sentiment` |
| **ForecastAgent** | `predict_signal`, `predict_growth_quantiles`, `monte_carlo(garch_vol)`, `get_model_metrics` | No | `forecast` |
| **RiskManager** | `vol_target_size`, `atr_stops`, `drawdown_estimate` | Summary only | `risk`; may veto (e.g. crisis regime + conservative profile → no buy) |
| **DecisionAgent** | none (reads state) | Yes, structured output | `decision` |
| **Critic** | `verify_numbers(draft, state)` (deterministic) + LLM consistency check | Yes | `critique`; routes back to DecisionAgent if issues and `revisions < 2` |
| **ReportAgent** | none | Yes | `report` (markdown narrative + all structured results for charts) |
| **PortfolioAgent** (batch mode) | `correlation_matrix`, `rank_opportunities` | Summary | ranked list + diversification notes |

## Decision logic

DecisionAgent must not decide purely by LLM judgment. Compute a deterministic **composite score** first,
then let the LLM explain it and adjust only within guardrails:

```
score = w_f * (P(buy) - P(sell))          # forecast model, w_f = 0.30
      + w_t * technical_score             # trend/momentum, w_t = 0.15
      + w_u * fundamental.score           # w_u = 0.25
      + w_s * sentiment.score             # w_s = 0.20
      - w_v * vol_penalty(regime, profile)# w_v = 0.10
action = buy if score > +0.15, sell if score < -0.15, else hold
confidence = clip(|score| * model_calibration_factor, 0, 1)
```

- Weights live in config and are tuned by backtest, not by hand once data exists.
- RiskManager vetoes override the action (record the veto in `rationale`).
- If `forecast.backtest_sharpe` < benchmark, drop `w_f` to 0.15 and say so in the rationale.
- Earnings within 5 trading days → cap confidence at 0.5 and add a warning.

## Prompt rules (all LLM nodes)

System prompt template:

```
You are the {role} in an investment research team. You explain results produced by quantitative tools.
- Use ONLY the numbers in the TOOL RESULTS block. Never compute or invent numbers.
- Every claim must reference a field name from the tool results.
- If data is missing or the quality report has warnings, say so.
- This is research, not personalized financial advice.
Respond in the JSON schema provided.
```

- Keep prompts short: a 3B model degrades with long context. Pass compact JSON, not raw DataFrames.
- Temperature 0–0.2. `num_ctx` 4096 for Ollama.
- Wrap every LLM call: `with_structured_output` → on `ValidationError` retry once with the error appended →
  on second failure use a deterministic template summary and append to `errors`.

## Graph wiring (`app/agents/graph.py`)

```python
g = StateGraph(AgentState)
for name, fn in NODES.items():
    g.add_node(name, fn)
g.add_edge(START, "data")
for analyst in ["volatility", "technical", "fundamental", "sentiment", "forecast"]:
    g.add_edge("data", analyst)
    g.add_edge(analyst, "risk")          # fan-in: risk waits for all analysts
g.add_edge("risk", "decision")
g.add_edge("decision", "critic")
g.add_conditional_edges("critic", route_after_critic, {"revise": "decision", "ok": "report"})
g.add_edge("report", END)
graph = g.compile(checkpointer=checkpointer)
```

Stream to the client with `graph.astream(input, config, stream_mode=["updates", "custom"])` and translate
into SSE events: `{"type": "node_finished", "node": "volatility", "payload": {...}, "ts": ...}`.

## Testing agents

- Fake LLM returning canned JSON for each node; assert state fields are populated and typed.
- Golden-ticker test with fixture data: graph completes end-to-end in < 60 s on CPU with the real Ollama model
  (mark as `@pytest.mark.slow`).
- Critic test: inject a draft with a wrong number and assert it routes to `revise`.
