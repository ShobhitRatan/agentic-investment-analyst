"""Application settings. Every environment variable the backend reads is declared here."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
# On Vercel only /tmp is writable, there is no Ollama, and work must happen inside a request.
ON_VERCEL = bool(os.environ.get("VERCEL"))


def _writable_dir(local: Path, vercel_name: str) -> Path:
    """Vercel functions can write only under /tmp. Local runs keep the project and cache paths."""
    if os.environ.get("VERCEL"):
        return Path("/tmp") / vercel_name
    return local


def _default_llm_provider() -> Literal["ollama", "none"]:
    """The hosted app has no local Ollama, so agents use templates unless a hosted key is set."""
    return "none" if os.environ.get("VERCEL") else "ollama"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    @field_validator("anthropic_api_key", "chat_api_key", mode="before")
    @classmethod
    def _blank_key_is_none(cls, value: object) -> object:
        return value or None

    app_name: str = "Autonomous Investment Analysis Agent"
    cors_origins: list[str] = ["http://localhost:5173"]

    # --- Data providers (one per market, so markets can switch independently) ---
    data_provider_us: str = "yahoo"
    data_provider_in: str = "yahoo"

    # --- Database (a postgres:// URL). None: SQLite files in data_dir. ---
    database_url: str | None = None  # analysis runs and the track record
    # Only the track record: set on the computer that runs the daily job, so the hosted app shows
    # its results while local analysis runs stay local.
    paper_database_url: str | None = None

    # --- Cache ---
    data_dir: Path = Field(default_factory=lambda: _writable_dir(BACKEND_DIR / ".data", "invest-agent"))
    # Prices for index-wide jobs (~1,000 stocks, refreshed daily). Kept in the user's local app data,
    # not in the project, so a synced folder (OneDrive) does not re-upload ~400 MB a day.
    bulk_data_dir: Path = Field(
        default_factory=lambda: _writable_dir(
            Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "invest-agent",
            "invest-agent-bulk",
        )
    )
    cache_ttl_daily_seconds: int = 12 * 60 * 60
    cache_ttl_intraday_seconds: int = 15 * 60

    # --- Yahoo Finance (yfinance) ---
    yahoo_max_concurrency: int = 4
    yahoo_max_retries: int = 4

    # --- Data quality ---
    max_ffill_sessions: int = 2
    outlier_z_threshold: float = 8.0
    # Hard minimum of clean daily bars. Kept low so recent listings (IPOs) can be analyzed; they
    # get a short-history warning and capped confidence instead (features/service.py).
    min_usable_rows: int = 5

    # --- Market economics (used from Phase 4 on; update the fallbacks periodically) ---
    risk_free_fallback_us: float = 0.04
    risk_free_fallback_in: float = 0.055
    round_trip_cost_bps_us: float = 5.0
    round_trip_cost_bps_in: float = 25.0

    # --- ML models (Phase 3) ---
    model_dir: Path = BACKEND_DIR / "app" / "models" / "artifacts"  # binaries, gitignored
    model_reports_dir: Path = BACKEND_DIR / "model_reports"  # metrics JSON, committed
    tuning_dir: Path = BACKEND_DIR / "tuning"  # checkpoints and tuned params, gitignored
    tuning_log_dir: Path = BACKEND_DIR / "tuning_logs"  # one log per study, committed
    train_period: str = "10y"
    train_universe_us: list[str] = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "JPM", "JNJ", "XOM", "PG",
        "KO", "WMT", "UNH", "HD", "BAC",
    ]
    train_universe_in: list[str] = [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
        "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS",
        "KOTAKBANK.NS", "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS",
    ]
    signal_horizon_days: int = 21  # buy/sell/hold label looks this far ahead
    label_vol_multiple: float = 0.5  # move threshold = multiple x expected move over horizon
    walk_forward_splits: int = 5
    # Long-run expected annual market return used as GBM drift (assumption; review yearly)
    expected_return_us: float = 0.08
    expected_return_in: float = 0.11
    growth_blend_weight: float = 0.5  # weight on LightGBM quantiles vs. GBM quantiles

    # --- Fundamentals and news (Phase 5) ---
    cache_ttl_fundamentals_seconds: int = 6 * 60 * 60
    cache_ttl_news_seconds: int = 30 * 60
    news_max_items: int = 20
    cache_ttl_search_seconds: int = 24 * 60 * 60

    # --- LLM (Phase 5). "none" runs every agent on its deterministic fallback. ---
    # ollama: a model already pulled locally. openai: any OpenAI-compatible host (xAI, OpenAI,
    # OpenRouter). anthropic: Claude. Switch providers in backend/.env; no code change required.
    llm_provider: Literal["ollama", "anthropic", "openai", "none"] = Field(
        default_factory=_default_llm_provider
    )
    llm_model: str = "qwen2.5:3b-instruct"
    llm_fallback_model: str = "llama3.2:3b"  # used if llm_model is not pulled in Ollama
    # Models that label headlines; their labels are averaged. In a 360-headline test the average beat
    # either model alone, and llama3.2 beat qwen2.5 (scripts/compare_llms.py). One entry is fine too.
    llm_sentiment_models: list[str] = ["llama3.2:3b", "qwen2.5:3b-instruct"]
    # Every model above drafts the summary and the better draft is kept (slower; the daily job turns it on).
    report_best_of_models: bool = False
    ollama_base_url: str = "http://localhost:11434"
    # Thinking models (Qwen 3/4, and others) reason by default. Structured JSON is more reliable
    # and faster with reasoning off. Set true only when a caller wants the reasoning trace.
    llm_reasoning: bool = False
    anthropic_model: str = "claude-haiku-5-5"
    anthropic_api_key: SecretStr | None = None  # turns on Claude for the chat; each answer costs money
    # Qwen and Llama on a hosted service with an OpenAI-style API, for the chat on the deployed app.
    # Both write an answer and the better one is shown. Costs well under a cent for each answer.
    chat_api_key: SecretStr | None = None
    chat_api_base_url: str = "https://openrouter.ai/api/v1"
    chat_api_models: list[str] = ["qwen/qwen3-30b-a3b-instruct-2507", "meta-llama/llama-4-scout"]
    site_url: str = "https://agentic-investment-analyst.vercel.app"  # where app/chat/worker.py looks facts up
    chat_daily_limit: int = 200  # paid answers a day over all users; after that the chat shows plain facts
    # The SEC asks automated clients to name themselves; add a contact email in .env (SEC_USER_AGENT).
    sec_user_agent: str = "InvestmentAnalysisAgent/1.0"
    # Stocks whose full reports the daily job writes for the hosted app (the default watchlists).
    publish_tickers_us: list[str] = ["AAPL", "MSFT", "NVDA", "JPM", "XOM"]
    publish_tickers_in: list[str] = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"]
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str | None = None  # default: the OpenAI API; set for xAI, OpenRouter, etc.
    openai_api_key: str | None = None  # or the OPENAI_API_KEY environment variable
    # Folder of the screening skills on this computer (app/screen). Their text stays out of the project.
    screen_skills_dir: Path = Field(default_factory=lambda: Path.home() / ".claude" / "skills")
    paper_news_labels_per_run: int = 400  # daily job: about 1 s per headline with two models
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096
    llm_timeout_seconds: float = 90.0
    # How structured output is requested. auto: json_schema for Ollama and OpenAI-compatible hosts,
    # function_calling for Anthropic. qwen2.5 returns empty tool calls with function_calling.
    llm_structured_method: Literal["auto", "json_schema", "function_calling"] = "auto"

    # --- Agents (Phase 5) ---
    analysis_period: str = "2y"  # price history the analysts look at
    analysis_max_tickers: int = 10
    agent_max_concurrency: int = 2  # tickers analyzed at once in a batch
    agent_max_revisions: int = 2  # Critic -> DecisionAgent loops
    agent_max_runs_kept: int = 100  # finished runs kept in memory (older ones load from the store)
    # runs kept in the store (latest report per ticker always kept); None: never delete any
    agent_max_runs_stored: int | None = 500
    agent_runs_db: Path | None = None  # default: <data_dir>/analysis.sqlite
    agent_checkpointer: Literal["sqlite", "memory"] = "memory" if ON_VERCEL else "sqlite"
    runs_in_request: bool = ON_VERCEL  # serverless: see app/agents/runs.py
    agent_checkpoint_path: Path | None = None  # default: <data_dir>/checkpoints.sqlite
    # Composite decision score. Judgment, not backtested: no long history of news exists to test the
    # sentiment weight, so qualitative inputs (fundamental + sentiment) were raised by choice.
    decision_weights: dict[str, float] = {
        "forecast": 0.30,
        "technical": 0.15,
        "fundamental": 0.25,
        "sentiment": 0.20,
        "volatility": 0.10,
    }
    decision_weight_forecast_weak: float = 0.15  # used when the model's backtest trails buy-and-hold
    decision_threshold: float = 0.15  # buy above +threshold, sell below -threshold
    decision_confidence_scale: float = 2.0  # buy/sell confidence = |score| x scale, capped at 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
