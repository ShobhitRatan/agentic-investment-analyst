# Agentic Investment Analyst

A full-stack, multi-agent stock analysis app for the **US** and **Indian (NSE / BSE)** markets.
It analyzes volatility, times buy / hold / sell signals and projects growth ranges, with every
number traceable to a tool result and every model checked out of sample before it is used.

> Research and education only. Not investment advice.

## What it does

- **Data**: Yahoo Finance (free, for the proof of concept) behind a provider interface, cleaned
  against the NYSE / NSE trading calendars, with a data-quality report on every response.
- **Quant models (CPU only)**: volatility estimators and cone, GJR-GARCH forecasts, a 3-state
  HMM regime filter, LightGBM signal and growth-quantile models with purged walk-forward
  validation. A model is promoted only if it beats simple baselines out of sample, in most
  walk-forward periods, and after trading costs in a backtest.
- **Backtester**: rule-based and ML strategies vs. buy-and-hold and the market index, with
  execution lag and per-market trading costs.
- **Agents (LangGraph)**: data -> volatility, technical, fundamental, sentiment and forecast
  analysts in parallel -> risk manager -> decision <-> critic -> report. The action comes from a
  fixed composite score; a small local LLM (Ollama) only explains it, and the critic rejects any
  text whose numbers are not in the tool results. Runs stream live over SSE and are saved.
- **Fund holdings**: which of 36 large US investors hold a stock, from their public 13F reports to
  the SEC (`python -m app.funds.load`; the daily job picks up new ones). The reports cover US-listed
  shares only, so Indian stocks have none.
- **Chat**: answers questions from the saved data (fund holdings, portfolios, prices, news, analyses).
  The facts are looked up first; a model only words them, and an answer with a number or fund that is
  not in the facts is replaced by the facts themselves. With `CHAT_API_KEY`
  (OpenRouter), hosted Qwen and Llama both answer and the better answer is shown; with
  `ANTHROPIC_API_KEY`, Claude does. Both are paid per answer and capped by `CHAT_DAILY_LIMIT`. Without a
  key it uses the local model, and without that it shows the facts. A general question about a stock
  without a recent analysis runs and saves one first. A model on someone's own computer can write for the
  deployed app: `python -m app.chat.worker` there picks questions up from the shared database, lets the
  model look more facts up with a tool, and writes full reports for the stocks people asked about.
- **Frontend**: React + TypeScript + D3 dashboard: candlesticks with volatility regimes,
  indicators, volatility cone, projected-range fan chart, live agent graph, opportunity map,
  correlation heatmap, backtest equity and drawdown. Light and dark themes, table views for
  every chart, company-name search (e.g. "Anthropic" -> ANT).

## Layout

```
backend/    FastAPI + LangGraph + ML models (Python 3.13)
frontend/   React 19 + TypeScript + Vite + D3 v7
.claude/skills/investment-agent-builder/   project spec and design notes
```

## Quick start

### macOS

Python 3.13 via `uv`, and Node. The local model is whichever Ollama tag is set in `backend/.env`.

```bash
./scripts/setup-mac.sh
./scripts/dev-mac.sh
```

`backend/.env` points the agents at the local Ollama tag `qwen4:35b-a3b`. The setup script also installs LightGBM's OpenMP runtime when Homebrew is not present.

To use a hosted OpenAI-compatible model instead, set `LLM_PROVIDER=openai`, `OPENAI_MODEL`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY` in `backend/.env`.

### Windows

```powershell
# backend
cd backend
conda env create -f environment.yml
conda activate invest-agent-313
uvicorn app.main:app --reload --port 8000      # API docs at http://localhost:8000/docs

# frontend (second terminal)
cd frontend
npm install
npm run dev                                    # http://localhost:5173

# optional: local LLM for the agents' explanations (works without it, using templates)
ollama pull qwen2.5:3b-instruct
```

Train the models per market with `python -m app.models.train --market US` (or `IN`) from
`backend/`. See [backend/README.md](backend/README.md) and [frontend/README.md](frontend/README.md)
for endpoints, tests and details.

## Vercel

The Vercel project uses Services (beta) so the React app and the FastAPI backend share one URL. `/api` is routed to the backend. Deploy from this directory with the Vercel CLI so the trained model files are uploaded; they are gitignored, and a Git deploy would leave them out.

The serverless filesystem is read-only except `/tmp`, so saved results live in the Postgres database (`DATABASE_URL`). The local Ollama models are not available on Vercel: the computer that runs the daily job writes the reports and headline scores to the same database (`PAPER_DATABASE_URL`).

```bash
vercel deploy --prod
```

Deploy only when code or trained models change. New data needs no deploy: the site reads the database.

### Daily job

The track record, portfolio and watchlist reports on the site come from `python -m app.paper.daily`, run by
someone's computer on weekdays. Both computers need `PAPER_DATABASE_URL` in `backend/.env`. From `backend/`:

| Computer | Schedule it | Runs at |
|---|---|---|
| Windows (main) | `powershell -ExecutionPolicy Bypass -File scripts\schedule_daily.ps1` | 18:30 |
| Mac (backup) | `./scripts/schedule_daily.sh` | 20:30 and 23:30 |

If a market's latest closing prices are not published yet, the job uses the trading day before, but only while
that market is closed, so that no result is known when a decision is recorded.
The later run skips a market the earlier one finished. A computer that is shut down at that time records
nothing. Once a month the first computer to get there retrains the agents, after the day's results are saved.
New agents are shared through the database (`app/paper/models.py`), so both computers use the same ones.
Check the Mac with `./scripts/schedule_daily.sh status`.

## Tests

```powershell
cd backend;  pytest -q; ruff check .; mypy app
cd frontend; npm test; npm run typecheck; npm run lint
```
