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
  key it uses the local model, and without that it shows the facts.
- **Frontend**: React + TypeScript + D3 dashboard: candlesticks with volatility regimes,
  indicators, volatility cone, projected-range fan chart, live agent graph, opportunity map,
  correlation heatmap, backtest equity and drawdown. Light and dark themes, table views for
  every chart, company-name search (e.g. "Anthropic" -> ANT).

## Layout

```
backend/    FastAPI + LangGraph + ML models (Python 3.12, conda)
frontend/   React 19 + TypeScript + Vite + D3 v7
.claude/skills/investment-agent-builder/   project spec and design notes
```

## Quick start

```powershell
# backend
cd backend
conda env create -f environment.yml
conda activate invest-agent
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

## Tests

```powershell
cd backend;  pytest -q; ruff check .; mypy app
cd frontend; npm test; npm run typecheck; npm run lint
```
