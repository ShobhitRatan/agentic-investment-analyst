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

## Setup (macOS, uv)

```bash
cd backend
uv venv --python 3.13 .venv
uv pip install -e '.[dev,openai]'
cp .env.example .env
# Set LLM_MODEL to an Ollama tag that `ollama list` shows, for example qwen4:35b-a3b.
```

## Run

```powershell
uvicorn app.main:app --reload --port 8000
```

On macOS, from `backend/` with the uv environment: `.venv/bin/uvicorn app.main:app --reload --port 8000`.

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

## Tune hyperparameters (hyperopt)

```powershell
python -m app.models.tune                                   # 3 models x 2 markets
python -m app.models.tune --markets US --models vol_outlook # one study
python -m app.models.tune --resume 20261225T150000          # continue an interrupted run
```

Each study runs 1,000 trials over broad ranges, shrinks the ranges to where the best 5% cluster,
then runs 300 more (`--broad-trials`, `--narrow-trials`). Trials are scored by out-of-sample skill
on the first three walk-forward periods. The winner and the defaults are then compared on the last
two periods, which the search never used; `app.models.train` uses tuned parameters only if they
win in both (`--default-params` ignores them). Training's own walk-forward report covers all five
periods, so with tuned parameters its first three are slightly optimistic.

Commit the logs in `tuning_logs/<run>/` (every trial, both search spaces, the holdout result).
Checkpoints and parameter files in `tuning/` are gitignored, so a fresh clone trains with the
defaults until you tune there.

## Position sizing with reinforcement learning (experimental)

```powershell
conda env update -f environment.yml         # once, to add PyTorch and Stable-Baselines3
python -m app.rl.train --market US                    # 15 stocks; also IN
python -m app.rl.train --market US --universe large   # 111 US / 104 Indian stocks
```

A PPO agent picks how much of a stock to hold (0-100%) from the volatility outlook, trend and
momentum. It does not predict prices and does not see news (no long news history exists). It is
promoted only if it beats buy-and-hold and the `vol_target` rule after costs, on years it never
trained on, in most years and for most random seeds. Result of 2026-12-25 (Dec 2023 - Dec 2026,
Sharpe ratio, 5 seeds averaged); **it did not pass in either market**, so nothing in the app
follows it. Compare it on the Backtest page as `ppo_sizing`.

| Market, stocks trained and tested on | PPO | Buy and hold | `vol_target` rule |
|---|---|---|---|
| US, 15 | 1.25 | 1.33 | 1.37 |
| US, 111 | 1.06 | 1.08 | 0.99 |
| India, 15 | -0.10 | 0.36 | 0.23 |
| India, 104 | 0.21 | 0.60 | 0.29 |

Rows with different stocks are not comparable with each other. Training on more stocks did not
improve results on the original 15 (US 1.22, India -0.07). These three test years have now been used
twice; judge any further change on newer data.

## Agent analysis (Phase 5)

```powershell
ollama pull qwen2.5:3b-instruct     # writes the text, labels headlines
ollama pull llama3.2:3b             # labels headlines; writes the text if qwen is missing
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
with a 3B model on CPU, more with two sentiment models.

Decision weights: forecast 0.30, fundamental 0.25, sentiment 0.20, technical 0.15, volatility 0.10
(`DECISION_WEIGHTS`). They are a judgment, not backtested. Sentiment averages the headline labels of
`LLM_SENTIMENT_MODELS`; newer headlines count more (half-life 7 days) and fewer than about three
fresh headlines pull the score toward 0.

`python scripts/compare_llms.py sentiment|text` compares the local models. On 180 held-out labeled
headlines (Dec 2026): llama3.2:3b 78% correct, qwen2.5:3b 73%; averaging both tracked the true
labels best (correlation 0.81 vs 0.80 and 0.68). Qwen writes the text: its explanations covered more
of the evidence in a read of 5 reports per model.

`LLM_PROVIDER=openai` sends the same structured calls to an OpenAI-compatible host. Set
`OPENAI_MODEL`, `OPENAI_API_KEY`, and, for xAI or OpenRouter, `OPENAI_BASE_URL`. Install that
client with `pip install -e .[openai]`. `GET /api/health` reports the model that is actually loaded.

| `GET /api/analysis/latest?tickers=AAPL&tickers=MSFT` | Newest saved report per ticker across runs, with ranking and correlation |

Runs, their events and every ticker's report are saved to `.data/analysis.sqlite`, so results
survive restarts (including `--reload`). Analyzing one ticker only replaces that ticker's latest
report. A run that was in progress when the server stopped is marked interrupted. LangGraph
checkpoints go to `.data/checkpoints.sqlite`.

## Which predictions are trustworthy

`python scripts/evaluate_targets.py --market US` (or `IN`) re-runs the out-of-sample study. As of
Dec 2026 (10 years, 15 stocks per market):

| Target | Accuracy | Naive | AUC | Most confident 20% |
|---|---|---|---|---|
| Price up in 21 / 63 sessions | ~54% / ~57% | ~57% / ~60% ("always up") | ~0.5 | no edge |
| Volatility rises over the next 21 sessions | ~70% | ~68% | ~0.77 | ~90% |

Only the volatility outlook is shipped as a prediction with a track record; buy/sell signals stay
unpromoted until a model passes the gates. The agents' text model defaults to
`qwen2.5:3b-instruct` via Ollama in JSON-schema mode (`LLM_STRUCTURED_METHOD=auto`); llama3.2:3b is
the fallback and is about 25% faster.

## Test

```powershell
pytest                 # offline, uses recorded fixtures in tests/fixtures
pytest -m live         # smoke test against real Yahoo Finance
ruff check . ; mypy app
python scripts/record_fixtures.py   # re-record fixtures
```
