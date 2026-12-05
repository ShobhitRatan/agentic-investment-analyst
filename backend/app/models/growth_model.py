"""Growth projection: a return *range* (p10 / p50 / p90) per horizon, never a single point.

Two estimates are blended:
  * LightGBM quantile regression on the feature panel (what the data says now), and
  * a lognormal / GBM range from GARCH volatility and a long-run market drift (what the
    textbook says over long horizons). The GBM part keeps 12-month projections sane where
    the ML model has few independent observations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import norm

from app.features.volatility import TRADING_DAYS

QUANTILES = (0.1, 0.5, 0.9)
QUANTILE_COLS = ["p10", "p50", "p90"]

GROWTH_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


@dataclass
class GrowthModel:
    models: dict[int, dict[float, Any]]  # horizon -> quantile -> fitted LGBMRegressor
    features: list[str]

    @property
    def horizons(self) -> list[int]:
        return sorted(self.models)

    def predict(self, X: pd.DataFrame) -> dict[int, pd.DataFrame]:
        """Forward log-return quantiles per horizon (sorted, so quantiles never cross)."""
        out = {}
        for h, by_q in self.models.items():
            raw = np.column_stack([by_q[q].predict(X[self.features]) for q in QUANTILES])
            out[h] = pd.DataFrame(np.sort(raw, axis=1), index=X.index, columns=QUANTILE_COLS)
        return out


def fit_growth_model(
    X: pd.DataFrame,
    targets: dict[int, pd.Series],
    params: dict[str, Any] | None = None,
    min_rows: int = 500,
) -> GrowthModel:
    """Horizons with fewer than `min_rows` labeled rows are skipped."""
    models: dict[int, dict[float, Any]] = {}
    for h, y in targets.items():
        mask = y.notna()
        if mask.sum() < min_rows:
            continue
        models[h] = {}
        for q in QUANTILES:
            reg = LGBMRegressor(objective="quantile", alpha=q, **{**GROWTH_PARAMS, **(params or {})})
            models[h][q] = reg.fit(X[mask], y[mask])
    return GrowthModel(models=models, features=list(X.columns))


def gbm_quantiles(sigma_annual: float, mu_annual: float, horizon_days: int) -> list[float]:
    """Log-return quantiles of geometric Brownian motion over `horizon_days`."""
    t = horizon_days / TRADING_DAYS
    mean = (mu_annual - 0.5 * sigma_annual**2) * t
    sd = sigma_annual * math.sqrt(t)
    return [mean + float(norm.ppf(q)) * sd for q in QUANTILES]


def blend(ml: list[float] | None, gbm: list[float], weight_ml: float) -> list[float]:
    if ml is None:
        return list(gbm)
    mixed = [weight_ml * a + (1 - weight_ml) * b for a, b in zip(ml, gbm, strict=True)]
    return sorted(mixed)


def to_cagr(log_return: float, horizon_days: int) -> float:
    return math.exp(log_return * TRADING_DAYS / horizon_days) - 1


def pinball_loss(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    diff = y - pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def growth_metrics(y: pd.Series, pred: pd.DataFrame, train_y: pd.Series) -> dict[str, float]:
    """Pinball skill vs. the unconditional training quantiles, plus 10-90 band coverage."""
    yv = y.to_numpy()
    out: dict[str, float] = {"n": float(len(yv))}
    skills = []
    for q, col in zip(QUANTILES, QUANTILE_COLS, strict=True):
        model_loss = pinball_loss(yv, pred[col].to_numpy(), q)
        base_loss = pinball_loss(yv, np.full_like(yv, float(train_y.quantile(q))), q)
        skill = 1 - model_loss / base_loss if base_loss > 0 else 0.0
        out[f"pinball_skill_{col}"] = skill
        skills.append(skill)
    out["pinball_skill_mean"] = float(np.mean(skills))
    inside = (yv >= pred["p10"].to_numpy()) & (yv <= pred["p90"].to_numpy())
    out["coverage_10_90"] = float(np.mean(inside))  # ideal: 0.80
    return out
