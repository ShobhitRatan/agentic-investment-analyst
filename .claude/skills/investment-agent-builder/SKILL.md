---
name: investment-agent-builder
description: Build and extend the Autonomous Investment Analysis Agent — a full-stack app (FastAPI + LangGraph multi-agent backend, Yahoo Finance data for US and India (NSE/BSE) markets, CPU-friendly ML models, React + TypeScript + D3 frontend) that analyzes stock volatility, generates buy/sell/hold timing signals, and projects growth rates. Use when scaffolding the project, adding or changing agents, data pipelines, ML models, API endpoints, D3 charts, backtests, or preparing the product for commercial release.
---

# Autonomous Investment Analysis Agent — Build Instructions

## 1. Product goal

A self-hostable, sellable web app where a user enters one or more tickers and a team
of AI agents:

**Markets in scope: United States (NYSE/NASDAQ) and India (NSE/BSE).** Every market-specific
value (benchmark, volatility index, calendar, currency, risk-free rate, costs) comes from a
`MarketProfile` (see §5), never hard-coded.

1. Pulls and cleans market + fundamental data (Yahoo Finance for the proof of concept).
2. Measures and forecasts **volatility** (historical, realized, GARCH, regime).
3. Decides **when to buy, sell, or hold**, with a confidence score and the reasons.
4. Projects a **growth rate** (expected return range over 1M / 3M / 12M horizons).
5. Shows all of it in interactive D3 visualizations, including the agents' reasoning trail.

Every number shown to the user must come from deterministic code (pandas / numpy /
trained models). The LLM's job is **orchestration, synthesis and explanation**, never
arithmetic or inventing figures.

## 2. Stack decisions (settled — do not re-litigate)

| Layer | Choice | Why |
|---|---|---|
| Backend framework | **FastAPI** (not Flask) | Async I/O for parallel data fetches, native Pydantic schemas shared with LangChain tools, auto OpenAPI docs → generated TS client, built-in SSE/WebSocket for streaming agent progress |
| Agent orchestration | **LangGraph** (graph + state + checkpoints), **LangChain** for tools, prompts, model wrappers | Explicit, debuggable multi-agent graph; resumable runs |
| LLM (default) | **Ollama** running `qwen2.5:3b-instruct` (fallback `llama3.2:3b`), via `langchain-ollama` | Runs on CPU with ~4–6 GB RAM; supports tool calling |
| LLM (optional) | Pluggable provider via env var (`LLM_PROVIDER=ollama|anthropic|openai`) | Paying customers may want a hosted model; e.g. `claude-haiku-5-5` for cheap, fast cloud runs |
| Quant/ML models | **scikit-learn, LightGBM, `arch` (GARCH), statsmodels**; optional small PyTorch LSTM | All train in seconds–minutes on CPU |
| Data (PoC) | **yfinance** behind a `MarketDataProvider` interface | Free; covers US and India (NSE `.NS`, BSE `.BO`). Swapped for paid APIs after the PoC (see §5 and §10) |
| Market calendars | `pandas_market_calendars` (NYSE, NSE) | Correct trading days and holidays per market |
| Storage | SQLite (dev) → PostgreSQL (prod) via SQLAlchemy 2.x; Parquet cache for price history | Cheap, simple |
| Jobs / scheduling | APScheduler (dev) → Celery/RQ + Redis (prod) | Nightly refresh, retraining, watchlist alerts |
| Frontend | **React 19 + TypeScript (strict) + Vite**, **D3 v7**, TanStack Query, Zustand, React Router, Tailwind CSS v4, openapi-fetch + generated types | D3 for all charts; React owns the DOM shell, D3 owns the SVG inside |
| Testing | pytest + pytest-asyncio, Vitest + React Testing Library, oxlint, Playwright (e2e, later) | |
| Packaging | Docker Compose (api, worker, ollama, db, redis, web) | One-command install for customers |

## 3. Repository layout

```
/
├── backend/
│   ├── pyproject.toml              # uv or poetry; Python 3.11+
│   ├── app/
│   │   ├── main.py                 # FastAPI app factory, CORS, routers
│   │   ├── config.py               # pydantic-settings; all env vars here
│   │   ├── api/                    # routers: analysis.py, market.py, backtest.py, auth.py, watchlist.py
│   │   ├── schemas/                # Pydantic request/response models (single source of truth)
│   │   ├── data/
│   │   │   ├── provider.py         # MarketDataProvider protocol
│   │   │   ├── yahoo.py            # YahooProvider (yfinance) — PoC default for US + India
│   │   │   ├── markets.py          # MarketProfile for US and IN; ticker → market resolution
│   │   │   ├── cleaning.py         # validation, gap fill, split/dividend adjust, outliers
│   │   │   └── cache.py            # Parquet + TTL cache
│   │   ├── features/               # indicators.py, volatility.py, fundamentals.py
│   │   ├── models/                 # ML: train.py, predict.py, registry.py, artifacts/ (gitignored)
│   │   ├── agents/
│   │   │   ├── state.py            # LangGraph TypedDict state
│   │   │   ├── graph.py            # build_graph()
│   │   │   ├── llm.py              # get_llm() provider factory
│   │   │   ├── tools/              # LangChain @tool wrappers around features/ and models/
│   │   │   └── nodes/              # one file per agent (see references/agent-graph.md)
│   │   ├── backtest/               # engine.py, metrics.py
│   │   ├── db/                     # SQLAlchemy models, alembic migrations
│   │   └── workers/                # scheduled jobs
│   └── tests/
├── frontend/
│   ├── package.json
│   ├── src/
│   │   ├── api/                    # generated client (openapi-typescript) + TanStack Query hooks
│   │   ├── charts/                 # one D3 chart component per file (see references/frontend-viz.md)
│   │   ├── components/             # layout, forms, cards, AgentTimeline
│   │   ├── pages/                  # Dashboard, TickerDetail, Backtest, Watchlist, Settings
│   │   ├── store/                  # Zustand stores
│   │   └── types/
│   └── tests/
├── docker-compose.yml
├── .env.example
└── .claude/skills/investment-agent-builder/   # this skill
```

## 4. Build order (phases)

Work phase by phase. Each phase ends with passing tests and something runnable.

1. **Data layer** — `MarketDataProvider` protocol + `YahooProvider`; cleaning pipeline; Parquet cache.
   Endpoint `GET /api/market/{ticker}/history`. Tests use recorded fixtures, never live Yahoo calls.
2. **Feature engineering** — indicators and volatility metrics as pure functions `DataFrame -> DataFrame`.
   Unit-test each against hand-computed values. Built in `app/features/`: `indicators.py`, `volatility.py`,
   `market.py` (beta/correlation/relative strength vs. benchmark, volatility index), `service.py`
   (fetches an extra warm-up year, then trims to the requested period). Regime here is rule-based
   (1-year percentile of 20-day vol); the HMM version comes in Phase 3. Fundamentals move to Phase 3/5.
   `tests/test_no_lookahead.py` compares full vs. truncated runs (including a cut inside warm-up
   windows) — every new feature builder must be added to its `BUILDERS`.
3. **ML models** — volatility forecaster, direction/return classifier, growth projector (see §6).
   Training script with walk-forward validation; saves artifacts + metrics JSON to a registry.
   Built in `app/models/`: `labels.py` (vol-scaled buy/hold/sell labels), `dataset.py` (scale-free
   `FEATURE_COLUMNS` panel), `validation.py` (purged walk-forward), `volatility_model.py` (GJR-GARCH,
   fit on demand), `regime_model.py` (3-state HMM with a hand-written *forward filter* — hmmlearn's
   predict/predict_proba are smoothed and look ahead), `signal_model.py`, `growth_model.py`
   (LightGBM quantiles blended with GBM), `registry.py` (versions + `CURRENT` pointer), `train.py`
   (CLI + promotion gates), `predict.py` (Forecaster → `GET /api/market/{ticker}/forecast`).
   Promotion gates: signal needs Brier skill > 0 and buy edge > 0 out of sample, both positive in a
   strict majority of walk-forward periods (a period without buy calls does not count), and (since
   Phase 4) a net-of-cost backtest Sharpe above buy-and-hold on its OOS predictions; growth needs 1M
   pinball skill > 0 and 10–90 coverage in [0.65, 0.95]. A rejected model is still saved for
   inspection; the forecast falls back to GBM-only growth and no signal, with a warning.
   Volatility outlook (`vol_outlook.py`, added Dec 2026): P(realized vol over the next 21 sessions >
   today's 20-day vol). `scripts/evaluate_targets.py` compared targets out of sample (10y, 15 stocks
   per market): price direction (21d / 63d) had no skill (AUC ~0.5, below "always up"); volatility
   direction did (AUC ~0.77, ~70% accuracy vs ~68% naive, ~90% on the most confident 20%, both
   markets). Gate: AUC >= 0.6, beats the naive mean-reversion rule overall and beats both baselines
   in a majority of folds. Uncalibrated LightGBM is used (it scored higher and was already well
   calibrated). The UI and agents quote the out-of-sample accuracy at the prediction's confidence
   level (the reliability table), never the raw probability; the risk manager cuts size by 25% when
   a rise is likely (P >= 0.65 at a level with >= 70% historical accuracy). Do not promise
   80-90% accuracy on price direction: no honest model gets there.
4. **Backtester** — runs any signal function over history and reports metrics. Every model and
   every rule-based signal must be backtested before it is wired into an agent.
   Built in `app/backtest/`: `engine.py` (position = target shifted by `lag` >= 1 bars, half the
   round-trip cost charged per unit traded, long-only by default, trade ledger incl. exit cost),
   `metrics.py` (CAGR, Sharpe, Sortino, max drawdown + duration, Calmar, hit rate, exposure,
   turnover, cost drag), `strategies.py` (buy_and_hold, sma_cross, momentum_12_1, rsi_reversion,
   trend_vol_filter, vol_target, ml_signal — textbook parameters, never tuned on the test period),
   `evaluation.py` (ML backtest used by the promotion gate), `service.py` (strategy vs.
   buy-and-hold vs. market index). The ML strategy uses only the walk-forward OOS predictions
   saved at training time (`oos_predictions.parquet` per signal version), so it is limited to the
   training universe and the OOS window — never in-sample predictions.
5. **Agents** — LangGraph graph with tools calling phases 1–4. Endpoint `POST /api/analysis`
   (starts run, returns `run_id`) + `GET /api/analysis/{run_id}/stream` (SSE events per node).
   Built in `app/agents/`: `state.py` (results stored as JSON dicts of the models in
   `app/schemas/analysis.py`, so checkpoints stay serializable), `tools.py` (deterministic scoring,
   support/resistance, sizing, stops, composite decision), `verify.py` (Critic's number check),
   `llm.py` (provider factory: `ollama` | `anthropic` | `none`; Ollama is probed and the LLM is
   disabled, not fatal, if it is down), `nodes.py`, `graph.py`, `portfolio.py` (ranking +
   correlation for multi-ticker runs), `runs.py` (live runs in memory, SSE with `Last-Event-ID`
   resume, SQLite checkpoints in `<data_dir>/checkpoints.sqlite`), `store.py` (RunStore in
   `<data_dir>/analysis.sqlite`: runs, events and per-ticker reports persist across restarts,
   including `uvicorn --reload`; runs cut off by a shutdown are marked interrupted; the latest
   report per ticker is never pruned). Fundamentals and news come
   from an optional `ReferenceDataProvider` capability (Yahoo implements it).
   Decisions made while building it (keep unless measured otherwise):
   - Analyst summaries are deterministic templates; the LLM is used only for headline sentiment,
     the decision rationale and the report intro (~6–15 s per call for a 3B model on CPU,
     ~45 s per ticker in total).
   - The action and confidence always come from the composite score; the LLM only explains.
   - The Critic is deterministic (number check). An LLM consistency check was skipped: a 3B
     model is a poor critic. Known gap: a correct number under the wrong label passes.
   - The report headline is always the template (small models phrase headlines as advice);
     the LLM writes an intro paragraph above the template sections.
   - Prompt payloads round floats to 4 decimals; list outputs given as a string are split.
6. **Frontend** — scaffold, generated API client, Dashboard + Ticker Detail with D3 charts,
   live agent timeline from SSE.
   Built in `frontend/` (see its README): `src/api/` (types generated from `backend/openapi.json`
   via `npm run gen:api`; refresh it with `python scripts/export_openapi.py`), `src/charts/` (one
   D3 component per chart on a shared `D3Chart` + `ChartFrame` with table view and accessible
   summary; `hover.ts` syncs crosshairs without React re-renders), `src/pages/` (Dashboard,
   TickerDetail, Backtest, Settings). Notes:
   - Palette from the dataviz reference, validated in both modes. Plain red/green fails deutan
     separation on dark, so dark "down" is `#e24d8b`; up candles are hollow as a second cue.
   - Not built yet (no backend data): historical signal-probability timeline (shown as a current
     probability bar), sector-relative fundamentals radar (shown as a fundamentals table),
     editing server settings from the UI (needs accounts, Phase 7).
   - `openapi-typescript` needs TypeScript 5, so `gen:api` runs it through `npx`; the project
     itself is on TypeScript 7.
7. **Productization** — auth, user watchlists, scheduled re-analysis + alerts, rate limiting,
   Docker Compose, billing hooks, disclaimers (see §10).

## 5. Data rules (Yahoo Finance for the PoC, US + India)

### Data source strategy

- **Proof of concept: yfinance only (free).** It is the only free source that covers both US and Indian
  stocks well. Accept its limits: unofficial, rate-limited, occasionally breaks when Yahoo changes, and
  fundamentals for Indian stocks are patchier than for US stocks (handle missing fields gracefully).
- **After the PoC**, add paid providers behind the same `MarketDataProvider` interface, chosen per market:
  - US: Tiingo (prices) + Financial Modeling Prep (fundamentals), or EODHD for both.
  - India: EODHD (covers NSE/BSE) or a broker API (Zerodha Kite Connect, Upstox, Angel One SmartAPI).
- Provider is selected per market in config (`DATA_PROVIDER_US`, `DATA_PROVIDER_IN`), so the two
  markets can switch independently. Nothing outside `app/data/` may import `yfinance`.

### Market profiles (`data/markets.py`)

| Field | US | India |
|---|---|---|
| Ticker format (Yahoo) | `AAPL` | `RELIANCE.NS` (NSE, default) / `RELIANCE.BO` (BSE) |
| Benchmark index | `^GSPC` (S&P 500), ETF `SPY` | `^NSEI` (Nifty 50), `^BSESN` (Sensex) |
| Volatility index | `^VIX` | `^INDIAVIX` |
| Calendar | NYSE | NSE |
| Timezone | America/New_York | Asia/Kolkata |
| Currency | USD | INR |
| Risk-free rate (for Sharpe) | 3-month US T-bill | 91-day India T-bill |
| Default round-trip cost | 5 bps | 25 bps (STT, exchange fees, stamp duty, GST — configurable) |

- Resolve the market from the ticker suffix; a bare Indian symbol (e.g. `TCS`) resolved via search
  defaults to NSE.
- Show prices in the stock's native currency. When comparing across markets (watchlist ranking,
  correlation), convert with `USDINR=X` and label the currency.
- Train ML models **per market** (separate feature normalization and benchmark features); do not mix
  US and Indian stocks in one model during the PoC.
- Sector comparisons use peers from the same market.

### Fetching and cleaning

- Fetch with `yf.Ticker(t).history(period=..., interval="1d", auto_adjust=True)`; also
  `.info`, `.financials`, `.balance_sheet`, `.cashflow`, `.earnings_dates`, `.news` for fundamentals/sentiment.
- Batch multi-ticker downloads with `yf.download(tickers, group_by="ticker", threads=True)`.
- **Cleaning pipeline** (`data/cleaning.py`), always in this order:
  1. Normalize the index to exchange-local trading dates (tz-naive), sort, drop duplicate dates.
  2. Drop rows where OHLC is all NaN.
  3. Validate before filling (so a bad row is never copied forward): missing close or price <= 0 or
     volume < 0 → drop; missing open/high/low → set to close; OHLC inconsistency ≤ 0.5% → repair, larger → drop.
  4. (daily only) Align to the market's trading calendar: holidays are not gaps; drop Yahoo's flat
     zero-volume placeholder bars on closed days; keep other off-calendar bars but report them (the calendar
     may be stale); forward-fill runs of ≤ 2 missing sessions (marked `filled`), report longer runs as gaps.
  5. Flag (do not remove) daily log returns with robust (median/MAD) |z| > 8 as possible bad ticks.
  6. Return a `CleanedSeries` object containing the DataFrame plus a `DataQualityReport` (gaps, drops, flags).
     The report is surfaced to agents and the UI.
- Cache raw responses as Parquet keyed by `(ticker, interval, date)`; TTL 15 min intraday, 12 h daily.
- yfinance is unofficial and rate-limited: wrap calls in retry with exponential backoff (`tenacity`),
  throttle concurrency (≤ 4), and never call it from inside a request handler without the cache.
- **No look-ahead**: any feature at date *t* uses only data available at the close of *t*.
  Labels use `shift(-h)`. Add a test that asserts this for every feature function.

## 6. Quant & ML models (CPU-only)

All models live in `backend/app/models/`, are trained by `python -m app.models.train --tickers ... `,
and are versioned in `models/registry.py` (artifact path, training window, metrics, feature list).

| Purpose | Model | Notes |
|---|---|---|
| Volatility now | Rolling std (20/60d), Parkinson, Garman-Klass, ATR | Annualize with √252 |
| Volatility forecast | **GARCH(1,1)** / GJR-GARCH via `arch` | Per ticker; 1–20 day horizon; produces a volatility cone |
| Volatility regime | 2–3 state Gaussian HMM (`hmmlearn`) or quantile buckets of realized vol | Labels: low / normal / high / crisis |
| Buy/sell timing | **LightGBM classifier** on technical + volatility + market features (benchmark + volatility index from the `MarketProfile`) | Target: forward 10–20d return beyond ± threshold → {sell, hold, buy}. Use class weights; calibrate probabilities (`CalibratedClassifierCV`) |
| Growth projection | **LightGBM quantile regression** (q = 0.1, 0.5, 0.9) for 21/63/252-day log return, blended with Monte Carlo GBM using GARCH vol | Output a range, never a single point. Annualize as CAGR |
| Fundamental score | Rule-based + z-scores vs. sector (P/E, PEG, revenue growth, margins, FCF yield, debt/equity) | Deterministic; no training needed |
| Optional | Small 1-layer LSTM (PyTorch, CPU) | Only if it beats LightGBM in walk-forward tests |

**Validation is mandatory**: walk-forward (expanding window, purged + embargoed by the label horizon).
Report hit rate, precision per class, Brier score, and the backtest of the resulting signal vs. buy-and-hold
(CAGR, Sharpe, Sortino, max drawdown, turnover), using the market's own benchmark, risk-free rate and
transaction costs from its `MarketProfile`. Do not ship a model
whose out-of-sample Sharpe does not beat the baseline; fall back to the rule-based signal instead.

## 7. Multi-agent design (LangGraph)

Full node specs, state schema, and prompts: **[references/agent-graph.md](references/agent-graph.md)**.

Summary of the graph:

```
START → DataAgent → ┬→ VolatilityAgent  ─┐
                    ├→ TechnicalAgent    ─┤
                    ├→ FundamentalAgent  ─┼→ RiskManager → DecisionAgent → Critic ─┬→ ReportAgent → END
                    ├→ SentimentAgent    ─┤                     ↑                   │
                    └→ ForecastAgent     ─┘                     └── revise (max 2) ─┘
```

Rules:
- Analyst nodes run in parallel (fan-out from DataAgent, fan-in at RiskManager).
- Each node writes a typed Pydantic result into state (`state["volatility"]`, etc.) — never free text only.
- LLM calls use `llm.with_structured_output(Schema)`; on parse failure retry once, then fall back to a
  deterministic summary. A 3B model will occasionally fail — the pipeline must still complete.
- Numbers come from tools; prompts tell the LLM to cite tool outputs and forbid inventing values.
  The Critic node checks every number in the draft against state and sends it back if any mismatch.
- Use a LangGraph checkpointer (SQLite / Postgres) so runs can be resumed and audited.
- Stream node start/finish events to the frontend over SSE.
- Batch/watchlist mode: run the graph per ticker with bounded concurrency, then a PortfolioAgent ranks them.

## 8. API contract (FastAPI)

| Method & path | Purpose |
|---|---|
| `GET /api/market/{ticker}/history?period=&interval=` | Cleaned OHLCV + data quality report |
| `GET /api/market/profiles` | US and India market settings (currency, benchmark, volatility index) |
| `GET /api/market/{ticker}/indicators?period=` | Columnar indicator series (`dates` + `series{name: [...]}`), incl. market-relative features |
| `GET /api/market/{ticker}/volatility?period=` | Volatility snapshot, regime, volatility cone, vol series |
| `GET /api/market/{ticker}/forecast` | Signal probabilities, 1M/3M/12M growth range, GARCH term structure, HMM regime |
| `GET /api/market/{ticker}/fundamentals` | Normalized fundamentals (ratios as decimals; 501 if the provider lacks them) |
| `GET /api/market/{ticker}/news` | Recent headlines |
| `GET /api/market/search?q=&market=` | Company name or symbol -> listings (US exchanges, NSE, BSE; equities, ETFs, indices), NSE before BSE; futures, crypto and foreign listings filtered out |
| `POST /api/analysis` `{tickers, horizon, risk_profile, market}` | Start agent run → 202 `{run_id, stream_url, result_url}` |
| `GET /api/analysis/{run_id}/stream` | SSE: `run_started`, `node_started`, `node_finished`, `ticker_finished` / `ticker_failed`, `portfolio`, `final` (no `token` events yet) |
| `GET /api/analysis/{run_id}` | Run status, one `AnalysisReport` per ticker, per-ticker errors, portfolio ranking (live runs from memory, finished ones from the run store) |
| `GET /api/analysis/latest?tickers=A&tickers=B` | Newest stored report per ticker across all runs + ranking / correlation over them; lets single-ticker runs update one entry |
| `GET /api/backtest/strategies` | Strategy names, descriptions, whether a trained model is needed |
| `POST /api/backtest` `{ticker, strategy, period, market, cost_bps, execution_lag, model_version}` | Columnar equity + drawdown (strategy, buy-and-hold, benchmark), position, metrics, trades; 422 if the run can't be done honestly |
| `GET/POST/DELETE /api/watchlist` | User watchlist (auth required) |
| `POST /api/models/train` (admin) | Trigger retraining |

- All schemas in `app/schemas/`. Generate the frontend client with
  `npx openapi-typescript http://localhost:8000/openapi.json -o src/api/schema.d.ts`.
- Long work (analysis, training) runs in background tasks/workers, never blocking the request.
- Version the API under `/api/v1` once a customer depends on it.

## 9. Frontend (React + TypeScript + D3)

Chart specs and the React↔D3 integration pattern: **[references/frontend-viz.md](references/frontend-viz.md)**.

Required views:
- **Dashboard**: watchlist cards (signal badge, confidence, 1M/3M/12M projected growth, volatility regime),
  ranked opportunities table, market regime banner.
- **Ticker detail**: candlestick + volume with buy/sell markers, volatility cone, forecast fan chart,
  signal-probability timeline, indicator panel, fundamentals radar, agent reasoning timeline.
- **Backtest**: equity curve vs. benchmark, drawdown chart, trade list, metrics table.
- **Settings**: risk profile, horizon, LLM provider, data provider per market (and the user's own data API keys).
- A market switch (US / India) on the Dashboard; prices show the native currency symbol ($ / ₹).

Rules: strict TypeScript (`"strict": true`, no `any`); D3 only touches the SVG inside a `ref`;
all charts are responsive (ResizeObserver), have tooltips, accessible labels, and light/dark themes;
every recommendation in the UI shows confidence and a "Not financial advice" disclaimer.

## 10. Commercialization checklist (required before selling)

- **Data licensing**: Yahoo Finance data via yfinance is for personal use; its terms do not permit
  redistribution or commercial resale, so it is for the PoC only. Most paid providers' standard plans are
  also internal-use only; showing their data to paying customers needs a redistribution license (NSE/BSE
  data has its own exchange licensing too). Simplest launch model: customers enter their own data API keys
  in Settings (they hold the license). Buy a redistribution license only for a hosted plan where you supply data.
- **Regulatory (both markets)**: buy/sell recommendations can count as regulated investment advice.
  - US: SEC / FINRA investment-adviser rules.
  - India: SEBI's Research Analyst and Investment Adviser regulations — selling stock recommendations to
    Indian users generally requires SEBI registration.
  Position the product as a research/educational analytics tool, show disclaimers on every signal, do not
  execute trades on users' behalf, and get legal review in each market before launch.
- **Model licenses**: confirm the LLM's license allows commercial use (Qwen2.5 3B and Llama 3.2 carry
  specific license terms — check them; prefer Apache-2.0 models where possible).
- **Multi-tenancy & security**: JWT auth (fastapi-users or Auth0/Clerk), per-user rate limits, secrets in env,
  no API keys in the frontend, audit log of every recommendation (inputs, model versions, output).
- **Billing**: Stripe subscriptions with tiered limits (tickers per watchlist, analyses/day, hosted LLM).
- **Reliability**: health checks, structured logging, Sentry, model performance monitoring (live hit rate vs.
  backtest), automated nightly retrain with a gate that refuses to promote a worse model.
- **Distribution**: Docker Compose for self-hosting; one hosted SaaS deployment.

## 11. Conventions

- Python: type hints everywhere, `ruff` + `mypy --strict` on `app/`, pure functions in `features/` and `models/`.
- No live network calls in unit tests; use recorded fixtures in `backend/tests/fixtures/`.
- Each agent node has a unit test with a fake LLM (`langchain_core.language_models.fake_chat_models`).
- Config only through `app/config.py`; document every variable in `.env.example`.
- Commit model metrics JSON, never model binaries or cached data.

## 12. Local dev commands (Windows / PowerShell)

Use **conda** (not venv/uv). The env is `invest-agent-313` (Python 3.13), defined in `backend/environment.yml`, which
installs `pyproject.toml` in editable mode. Miniconda lives at `~/miniconda3` and is not on the Bash
PATH; call `~/miniconda3/envs/invest-agent-313/python.exe` directly from tools.

```powershell
# Backend
cd backend; conda env create -f environment.yml; conda activate invest-agent
# after changing dependencies in pyproject.toml: conda env update -f environment.yml
ollama pull qwen2.5:3b-instruct
uvicorn app.main:app --reload --port 8000
pytest -q

# Frontend
cd frontend; npm install; npm run dev     # http://localhost:5173
npm run test; npm run typecheck

# Everything
docker compose up --build
```

## 13. Definition of done (per feature)

- [ ] Typed schemas on both sides; generated TS client updated.
- [ ] Unit tests pass; no look-ahead test passes for new features.
- [ ] Any new signal/model has a walk-forward backtest with metrics recorded.
- [ ] Agent output numbers trace back to tool outputs (Critic passes).
- [ ] Chart works at mobile width, in dark mode, with a tooltip and an aria-label.
- [ ] Disclaimer visible wherever a recommendation appears.
