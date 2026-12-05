"""Application settings. Every environment variable the backend reads is declared here."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "Autonomous Investment Analysis Agent"
    cors_origins: list[str] = ["http://localhost:5173"]

    # --- Data providers (one per market, so markets can switch independently) ---
    data_provider_us: str = "yahoo"
    data_provider_in: str = "yahoo"

    # --- Cache ---
    data_dir: Path = BACKEND_DIR / ".data"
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
    news_max_items: int = 10
    cache_ttl_search_seconds: int = 24 * 60 * 60

    # --- LLM (Phase 5). "none" runs every agent on its deterministic fallback. ---
    llm_provider: Literal["ollama", "anthropic", "none"] = "ollama"
    llm_model: str = "qwen2.5:3b-instruct"
    llm_fallback_model: str = "llama3.2:3b"  # used if llm_model is not pulled in Ollama
    ollama_base_url: str = "http://localhost:11434"
    anthropic_model: str = "claude-haiku-5-5"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096
    llm_timeout_seconds: float = 90.0

    # --- Agents (Phase 5) ---
    analysis_period: str = "2y"  # price history the analysts look at
    analysis_max_tickers: int = 10
    agent_max_concurrency: int = 2  # tickers analyzed at once in a batch
    agent_max_revisions: int = 2  # Critic -> DecisionAgent loops
    agent_max_runs_kept: int = 100  # finished runs kept in memory (older ones load from the store)
    agent_max_runs_stored: int = 500  # runs kept in the SQLite store (latest report per ticker always kept)
    agent_runs_db: Path | None = None  # default: <data_dir>/analysis.sqlite
    agent_checkpointer: Literal["sqlite", "memory"] = "sqlite"
    agent_checkpoint_path: Path | None = None  # default: <data_dir>/checkpoints.sqlite
    # Composite decision score (spec weights; retune by backtest once enough history exists)
    decision_weights: dict[str, float] = {
        "forecast": 0.40,
        "technical": 0.25,
        "fundamental": 0.20,
        "sentiment": 0.05,
        "volatility": 0.10,
    }
    decision_weight_forecast_weak: float = 0.15  # used when the model's backtest trails buy-and-hold
    decision_threshold: float = 0.15  # buy above +threshold, sell below -threshold
    decision_confidence_scale: float = 2.0  # buy/sell confidence = |score| x scale, capped at 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
