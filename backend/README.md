# Backend — Autonomous Investment Analysis Agent

FastAPI backend. Phase 1 (data layer) supports US (NYSE/NASDAQ) and India (NSE/BSE) via Yahoo Finance.

## Setup (conda)

```powershell
cd backend
conda env create -f environment.yml     # first time
conda env update -f environment.yml     # after dependency changes
conda activate invest-agent
copy .env.example .env                  # optional overrides
```

## Run

```powershell
uvicorn app.main:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs

| Endpoint | Example |
|---|---|
| `GET /api/health` | |
| `GET /api/market/profiles` | US and India market settings |
| `GET /api/market/{ticker}/history` | `/api/market/AAPL/history?period=1y` |
| | `/api/market/RELIANCE.NS/history` (NSE), `/api/market/TCS.BO/history` (BSE) |
| | `/api/market/TCS/history?market=IN` (bare symbol, defaults to NSE) |
| | `/api/market/^NSEI/history` (Nifty 50), `/api/market/^GSPC/history` (S&P 500) |
| `GET /api/market/{ticker}/indicators` | `/api/market/RELIANCE.NS/indicators?period=6mo` — RSI, MACD, SMAs, Bollinger, ATR, momentum, beta, volatility index, … |
| `GET /api/market/{ticker}/volatility` | `/api/market/AAPL/volatility` — snapshot, regime (low/normal/high/crisis), volatility cone |
| `GET /api/market/{ticker}/forecast` | `/api/market/TCS.NS/forecast` — buy/hold/sell probabilities, 1M/3M/12M growth range, GARCH forecast, HMM regime |
| `GET /api/market/{ticker}/fundamentals` | `/api/market/AAPL/fundamentals` — P/E, margins, growth, leverage, next earnings date |
| `GET /api/market/search` | `/api/market/search?q=anthropic` -> ANT; `?q=tata consult&market=IN` -> TCS.NS, TCS.BO |
| `GET /api/market/{ticker}/news` | `/api/market/RELIANCE.NS/news` — recent headlines |
| `GET /api/backtest/strategies` | Available strategies |
| `POST /api/backtest` | `{"ticker": "AAPL", "strategy": "sma_cross", "period": "5y"}` — equity and drawdown vs. buy-and-hold and the market index, metrics, trades. Optional: `market`, `cost_bps` (default: market round-trip cost, 5 US / 25 IN), `execution_lag` (bars, default 1), `model_version` (for `ml_signal`) |

Periods: `1mo 3mo 6mo 1y 2y 5y 10y max`. Intervals: `1d 1wk 1mo`.

Each response includes a `quality` report: dropped/repaired rows, forward-filled sessions, gaps,
bars on days the exchange calendar says were closed, and extreme moves flagged as possible bad ticks.

### Recently listed stocks (IPOs)

A stock needs only 5 clean daily bars to be analyzed. With fewer than 60 sessions it is treated
as a recent listing: indicators whose window is longer than the history are reported as not
applicable (null) rather than failing, volatility is estimated from all days since listing, the ML
models are skipped (GBM ranges only), and the agents cap decision confidence at 0.3.

## Train models (per market)

```powershell
python -m app.models.train --market US          # 15-stock US universe, 10 years
python -m app.models.train --market IN          # 15-stock NSE universe, 10 years
python -m app.models.train --market IN --tickers RELIANCE.NS TCS.NS INFY.NS
python -m app.models.train --market US --no-promote   # evaluate only
```

Each run does a purged walk-forward evaluation, fits final models, saves them under
`app/models/artifacts/` (gitignored) with metrics in `model_reports/` (commit these), and
promotes a model only if it beats simple base rates out of sample. Until a model is promoted,
`/forecast` still returns the GARCH forecast, the HMM regime and a GBM-only growth range, with a
warning instead of buy/sell probabilities.

Training also saves the signal model's walk-forward out-of-sample predictions. The signal gate
backtests them net of costs and promotes the model only if its Sharpe beats buy-and-hold. The
`ml_signal` backtest strategy replays these predictions, so it works only for tickers in the
training universe and only over the out-of-sample period.

## Agent analysis (Phase 5)

```powershell
ollama pull qwen2.5:3b-instruct     # or llama3.2:3b (used automatically if qwen is missing)
```

| Endpoint | |
|---|---|
| `POST /api/analysis` | `{"tickers": ["AAPL", "RELIANCE.NS"], "horizon": "3M", "risk_profile": "moderate"}` → 202 with `run_id` |
| `GET /api/analysis/{run_id}/stream` | Server-Sent Events: each agent's start/finish, per-ticker result, portfolio, `final` |
| `GET /api/analysis/{run_id}` | Status, one report per ticker (action, confidence, every agent's result, narrative), ranking |

Per ticker: DataAgent → Volatility, Technical, Fundamental, Sentiment and Forecast agents in
parallel → RiskManager → DecisionAgent ⇄ Critic → ReportAgent. The buy/hold/sell action comes
from a fixed composite score; the LLM only writes explanations, and the Critic rejects any LLM
text with numbers that are not in the tool results (falling back to templates). Without Ollama
(or with `LLM_PROVIDER=none`) everything still runs on templates. Expect about 45 s per ticker
with a 3B model on CPU.

| `GET /api/analysis/latest?tickers=AAPL&tickers=MSFT` | Newest saved report per ticker across runs, with ranking and correlation |

Runs, their events and every ticker's report are saved to `.data/analysis.sqlite`, so results
survive restarts (including `--reload`). Analyzing one ticker only replaces that ticker's latest
report. A run that was in progress when the server stopped is marked interrupted. LangGraph
checkpoints go to `.data/checkpoints.sqlite`.

## Test

```powershell
pytest                 # offline, uses recorded fixtures in tests/fixtures
pytest -m live         # smoke test against real Yahoo Finance
ruff check . ; mypy app
python scripts/record_fixtures.py   # re-record fixtures
```
