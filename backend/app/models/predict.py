"""Forecaster: one ticker -> signal probabilities, growth range, GARCH and regime.

Pieces degrade independently: a missing trained model or a failed GARCH fit becomes a
warning and a null section, never a failed request.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from app.config import Settings
from app.data.markets import MarketCode, ResolvedTicker
from app.features.service import FeatureService
from app.models.dataset import model_features
from app.models.growth_model import GrowthModel, blend, gbm_quantiles, to_cagr
from app.models.labels import GROWTH_HORIZONS
from app.models.regime_model import current_regime
from app.models.registry import ModelNotFoundError, ModelRegistry
from app.models.signal_model import SignalModel
from app.models.vol_outlook import VolOutlookModel
from app.models.volatility_model import GarchForecast, garch_forecast

log = logging.getLogger(__name__)

HORIZON_LABELS = {21: "1M", 63: "3M", 252: "12M"}
# The ML models were trained on rows with full feature history; above this share of missing
# inputs (e.g. a stock listed weeks ago) their output is out of distribution, so skip them.
MAX_MISSING_FEATURE_SHARE = 0.2


@dataclass
class GrowthBand:
    horizon_days: int
    label: str
    p10: float  # simple return over the horizon
    p50: float
    p90: float
    cagr_p50: float
    method: str  # "blend" (ML + GBM) or "gbm"


@dataclass
class SignalForecast:
    horizon_days: int
    probs: dict[str, float]
    model_version: str
    oos_metrics: dict[str, Any]


@dataclass
class VolOutlook:
    """P(realized vol over the next `horizon_days` > today's 20-day vol), with its OOS track record."""

    horizon_days: int
    p_rise: float
    direction: str  # "rise" or "ease"
    confidence: float  # max(p, 1 - p)
    historical_accuracy: float | None  # out-of-sample accuracy at this confidence level
    historical_cases: int
    oos_accuracy: float
    oos_naive_accuracy: float
    oos_auc: float
    oos_top20_accuracy: float
    model_version: str
    reliability: list[dict[str, float]] = field(default_factory=list)  # OOS accuracy by confidence


@dataclass
class Forecast:
    ticker: ResolvedTicker
    as_of: pd.Timestamp
    signal: SignalForecast | None
    growth: list[GrowthBand]
    garch: GarchForecast | None
    regime: str | None
    regime_probs: dict[str, float] | None
    growth_model_version: str | None
    warnings: list[str] = field(default_factory=list)
    vol_outlook: VolOutlook | None = None


class Forecaster:
    def __init__(self, features: FeatureService, registry: ModelRegistry, settings: Settings) -> None:
        self.features = features
        self.registry = registry
        self.settings = settings
        self._cache: dict[tuple[str, str, str], Any] = {}

    def _load(self, market: MarketCode, name: str) -> tuple[Any, str]:
        version = self.registry.current_version(market, name)
        if version is None:
            raise ModelNotFoundError(
                f"No validated {name} model for {market.value} "
                "(none trained, or none passed the out-of-sample gate)"
            )
        key = (market.value, name, version)
        if key not in self._cache:
            self._cache[key] = self.registry.load(market, name, version)[0]
        return self._cache[key], version

    def _expected_return(self, market: MarketCode) -> float:
        s = self.settings
        return s.expected_return_us if market == MarketCode.US else s.expected_return_in

    async def forecast(self, raw_ticker: str, market: MarketCode | None = None) -> Forecast:
        result = await self.features.get_features(raw_ticker, "10y", market)
        frame, ticker = result.frame, result.ticker
        warnings = list(result.warnings)
        close = frame["close"]
        X_last = model_features(frame).iloc[[-1]]
        missing = float(X_last.isna().mean(axis=1).iloc[0])
        use_ml = missing <= MAX_MISSING_FEATURE_SHARE
        if not use_ml:
            warnings.append(
                f"{missing:.0%} of the ML model inputs need more history than this stock has; "
                "no buy/sell probabilities, and growth ranges use the GBM model only."
            )

        garch, regime = await asyncio.gather(
            asyncio.to_thread(self._garch, close, warnings),
            asyncio.to_thread(self._regime, close, warnings),
        )
        signal = self._signal(ticker.market, X_last, warnings) if use_ml else None
        outlook = self._vol_outlook(ticker.market, X_last, warnings) if use_ml else None
        growth, growth_version = self._growth(ticker.market, X_last, garch, close, warnings, use_ml)
        return Forecast(
            ticker=ticker,
            as_of=pd.Timestamp(frame.index[-1]),
            signal=signal,
            growth=growth,
            garch=garch,
            regime=regime[0] if regime else None,
            regime_probs=regime[1] if regime else None,
            growth_model_version=growth_version,
            warnings=warnings,
            vol_outlook=outlook,
        )

    # --- pieces ---------------------------------------------------------------------------

    def _garch(self, close: pd.Series, warnings: list[str]) -> GarchForecast | None:
        try:
            return garch_forecast(close, horizon=max(GROWTH_HORIZONS))
        except Exception as exc:
            warnings.append(f"GARCH forecast unavailable: {exc}")
            return None

    def _regime(self, close: pd.Series, warnings: list[str]) -> tuple[str, dict[str, float]] | None:
        try:
            return current_regime(close)
        except Exception as exc:
            warnings.append(f"HMM regime unavailable: {exc}")
            return None

    def _signal(self, market: MarketCode, X: pd.DataFrame, warnings: list[str]) -> SignalForecast | None:
        try:
            model, version = self._load(market, "signal")
        except ModelNotFoundError as exc:
            warnings.append(f"{exc}; run: python -m app.models.train --market {market.value}")
            return None
        assert isinstance(model, SignalModel)
        probs = model.predict_proba(X).iloc[0]
        metrics = self.registry.record(market, "signal", version)["metrics"]
        keep = ("n", "brier_skill", "balanced_accuracy", "buy_edge", "buy_hit_rate")
        return SignalForecast(
            horizon_days=model.horizon,
            probs={str(k): float(v) for k, v in probs.items()},
            model_version=version,
            oos_metrics={k: metrics.get(k) for k in keep},
        )

    def _vol_outlook(self, market: MarketCode, X: pd.DataFrame, warnings: list[str]) -> VolOutlook | None:
        try:
            model, version = self._load(market, "vol_outlook")
        except ModelNotFoundError as exc:
            warnings.append(f"{exc}; run: python -m app.models.train --market {market.value}")
            return None
        assert isinstance(model, VolOutlookModel)
        p = float(model.predict(X).iloc[0])
        accuracy, cases = model.historical_accuracy(p)
        m = self.registry.record(market, "vol_outlook", version)["metrics"]
        return VolOutlook(
            horizon_days=model.horizon,
            p_rise=p,
            direction="rise" if p >= 0.5 else "ease",
            confidence=max(p, 1 - p),
            historical_accuracy=accuracy,
            historical_cases=cases,
            oos_accuracy=float(m["accuracy"]),
            oos_naive_accuracy=float(m["naive_accuracy"]),
            oos_auc=float(m["auc"]),
            oos_top20_accuracy=float(m["top20_accuracy"]),
            model_version=version,
            reliability=list(model.reliability),
        )

    def _growth(
        self,
        market: MarketCode,
        X: pd.DataFrame,
        garch: GarchForecast | None,
        close: pd.Series,
        warnings: list[str],
        use_ml: bool = True,
    ) -> tuple[list[GrowthBand], str | None]:
        ml: dict[int, list[float]] = {}
        version = None
        try:
            if not use_ml:
                raise ModelNotFoundError("skipped: insufficient history")
            model, version = self._load(market, "growth")
            assert isinstance(model, GrowthModel)
            ml = {h: df.iloc[0].tolist() for h, df in model.predict(X).items()}
        except ModelNotFoundError:
            if use_ml:
                warnings.append(f"No validated growth model for {market.value}; showing the GBM range only.")

        mu = self._expected_return(market)
        bands = []
        for h in GROWTH_HORIZONS:
            if garch is not None:
                sigma = garch.average_vol(h)
            else:
                sigma = float(close.pct_change().tail(252).std() * math.sqrt(252))
            gbm = gbm_quantiles(sigma, mu, h)
            q = blend(ml.get(h), gbm, self.settings.growth_blend_weight)
            bands.append(
                GrowthBand(
                    horizon_days=h,
                    label=HORIZON_LABELS[h],
                    p10=math.exp(q[0]) - 1,
                    p50=math.exp(q[1]) - 1,
                    p90=math.exp(q[2]) - 1,
                    cagr_p50=to_cagr(q[1], h),
                    method="blend" if h in ml else "gbm",
                )
            )
        return bands, version
