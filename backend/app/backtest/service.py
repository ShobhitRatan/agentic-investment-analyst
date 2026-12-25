"""BacktestService: ticker + strategy -> strategy vs. buy-and-hold vs. market index."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from app.backtest.engine import BacktestResult, run_backtest
from app.backtest.evaluation import ticker_predictions
from app.backtest.strategies import STRATEGIES, ml_signal_positions
from app.data.markets import MarketCode, ResolvedTicker
from app.data.provider import DataNotFoundError, ProviderUnavailableError
from app.features.market import align_to
from app.features.service import FeatureService
from app.models.registry import OOS_PREDICTIONS_FILE, ModelNotFoundError, ModelRegistry
from app.schemas.market import Period

PPO = "ppo_sizing"
PPO_POSITIONS_FILE = "oos_positions.parquet"


class BacktestUnavailableError(ValueError):
    """The requested backtest cannot be run honestly (e.g. no out-of-sample predictions)."""


@dataclass
class BacktestRun:
    ticker: ResolvedTicker
    strategy: str
    cost_bps: float
    risk_free: float
    lag: int
    strategy_result: BacktestResult
    buy_and_hold: BacktestResult
    benchmark: BacktestResult | None
    benchmark_symbol: str | None
    warnings: list[str] = field(default_factory=list)


class BacktestService:
    def __init__(self, features: FeatureService, registry: ModelRegistry) -> None:
        self.features = features
        self.registry = registry

    async def run(
        self,
        raw_ticker: str,
        strategy: str,
        period: Period = "5y",
        market: MarketCode | None = None,
        cost_bps: float | None = None,
        lag: int = 1,
        model_version: str | None = None,
    ) -> BacktestRun:
        if strategy not in STRATEGIES:
            raise BacktestUnavailableError(f"Unknown strategy {strategy!r}")
        result = await self.features.get_features(raw_ticker, period, market)
        ticker, frame = result.ticker, result.frame
        profile = ticker.profile
        warnings = list(result.warnings)
        cost = profile.round_trip_cost_bps if cost_bps is None else cost_bps

        fn = STRATEGIES[strategy].fn
        if fn is None:  # saved out-of-sample output only
            saved = self._ppo_target if strategy == PPO else self._ml_target
            target = saved(ticker, model_version, warnings)
            frame = frame.loc[target.index[0] : target.index[-1]]
            warnings.append(
                f"ML backtest limited to the model's out-of-sample period "
                f"{frame.index[0].date()} to {frame.index[-1].date()}."
            )
        else:
            target = fn(frame)

        close = frame["close"]
        rf = profile.risk_free_fallback

        def simulate(prices: pd.Series, position: pd.Series) -> BacktestResult:
            return run_backtest(prices, position, cost, risk_free=rf, lag=lag)

        strat = simulate(close, target)
        hold = simulate(close, pd.Series(1.0, index=close.index))

        bench, bench_symbol = None, None
        if ticker.symbol != profile.benchmark:
            try:
                b = await self.features.market_data.get_history(profile.benchmark, period, "1d")
                b_close = align_to(pd.DatetimeIndex(close.index), b.series.frame["close"]).dropna()
                if len(b_close) > 20:
                    bench = simulate(b_close, pd.Series(1.0, index=b_close.index))
                    bench_symbol = profile.benchmark
            except (DataNotFoundError, ProviderUnavailableError) as exc:
                warnings.append(f"Benchmark {profile.benchmark} unavailable: {exc}")

        return BacktestRun(
            ticker=ticker,
            strategy=strategy,
            cost_bps=cost,
            risk_free=profile.risk_free_fallback,
            lag=lag,
            strategy_result=strat,
            buy_and_hold=hold,
            benchmark=bench,
            benchmark_symbol=bench_symbol,
            warnings=warnings,
        )

    def _ppo_target(self, ticker: ResolvedTicker, version: str | None, warnings: list[str]) -> pd.Series:
        market = ticker.market
        promoted = self.registry.current_version(market, PPO)
        version = version or promoted or self.registry.latest_version(market, PPO)
        if version is None:
            raise BacktestUnavailableError(
                f"No PPO agent trained for {market.value}. "
                f"Run: python -m app.rl.train --market {market.value}"
            )
        try:
            saved = self.registry.load_frame(market, PPO, version, PPO_POSITIONS_FILE)["position"]
        except ModelNotFoundError as exc:
            raise BacktestUnavailableError(f"PPO agent {version} has no saved positions") from exc
        tickers = sorted(saved.index.get_level_values("ticker").unique())
        if ticker.symbol not in tickers:
            raise BacktestUnavailableError(
                f"PPO backtests exist only for the training universe of {market.value}: {', '.join(tickers)}"
            )
        if version != promoted:
            warnings.append(f"PPO agent {version} is experimental: it has not passed its out-of-sample gate.")
        target = saved.xs(ticker.symbol, level="ticker")
        return pd.Series(target.to_numpy(), index=pd.DatetimeIndex(target.index)).sort_index()

    def _ml_target(self, ticker: ResolvedTicker, version: str | None, warnings: list[str]) -> pd.Series:
        market = ticker.market
        promoted = self.registry.current_version(market, "signal")
        version = version or promoted or self.registry.latest_version(market, "signal")
        if version is None:
            raise BacktestUnavailableError(
                f"No signal model trained for {market.value}. "
                f"Run: python -m app.models.train --market {market.value}"
            )
        try:
            oos = self.registry.load_frame(market, "signal", version, OOS_PREDICTIONS_FILE)
        except ModelNotFoundError as exc:
            raise BacktestUnavailableError(
                f"Signal model {version} has no saved out-of-sample predictions; retrain it."
            ) from exc
        tickers = sorted(oos.index.get_level_values("ticker").unique())
        if ticker.symbol not in tickers:
            raise BacktestUnavailableError(
                f"ML backtests use out-of-sample predictions, which exist only for the training "
                f"universe of {market.value}: {', '.join(tickers)}"
            )
        if version != promoted:
            record = self.registry.record(market, "signal", version)
            gate = record.get("metrics", {}).get("backtest")
            warnings.append(
                f"Signal model {version} is not the promoted model (it did not pass the out-of-sample gate)."
                if gate is not None or promoted is None
                else f"Backtesting signal model {version}, not the promoted one."
            )
        return ml_signal_positions(ticker_predictions(oos, ticker.symbol))
