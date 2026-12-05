"""GARCH volatility forecasts (fit per ticker on demand; takes well under a second on CPU)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from arch import arch_model

from app.features.volatility import TRADING_DAYS, log_returns

GarchKind = Literal["garch", "gjr"]
MAX_OBS = 2520  # ~10 years; older data adds little and slows fitting


@dataclass
class GarchForecast:
    kind: GarchKind
    daily_variance: np.ndarray  # forecast daily variance (decimal^2) for days 1..horizon
    persistence: float
    long_run_vol: float | None  # annualized; None if the fit is non-stationary
    params: dict[str, float] = field(default_factory=dict)

    @property
    def term_structure(self) -> list[float]:
        """Annualized vol forecast for each future day."""
        return [math.sqrt(v * TRADING_DAYS) for v in self.daily_variance]

    def average_vol(self, horizon: int) -> float:
        """Annualized vol over the next `horizon` days (what option/risk sizing uses)."""
        h = min(horizon, len(self.daily_variance))
        return math.sqrt(float(np.mean(self.daily_variance[:h])) * TRADING_DAYS)


def _fit(returns_pct: pd.Series, kind: GarchKind) -> object:
    model = arch_model(
        returns_pct,
        mean="constant",
        vol="garch",
        p=1,
        o=1 if kind == "gjr" else 0,
        q=1,
        dist="t",
        rescale=False,
    )
    return model.fit(disp="off", show_warning=False)


def garch_forecast(
    close: pd.Series, horizon: int = 252, kind: GarchKind = "gjr", min_obs: int = 200
) -> GarchForecast:
    r = (100 * log_returns(close)).dropna().iloc[-MAX_OBS:]
    if len(r) < min_obs:
        raise ValueError(f"GARCH needs at least {min_obs} returns, got {len(r)}")
    res = _fit(r, kind)
    params = {k: float(v) for k, v in res.params.items()}  # type: ignore[attr-defined]
    fc = res.forecast(horizon=horizon, reindex=False)  # type: ignore[attr-defined]
    daily_var = np.asarray(fc.variance.values[-1], dtype=float) / 100**2

    persistence = params.get("alpha[1]", 0) + params.get("beta[1]", 0) + params.get("gamma[1]", 0) / 2
    long_run = None
    if persistence < 1:
        lr_daily_var = params["omega"] / (1 - persistence) / 100**2
        long_run = math.sqrt(lr_daily_var * TRADING_DAYS)
    return GarchForecast(kind, daily_var, persistence, long_run, params)


def evaluate_garch(
    close: pd.Series,
    horizon: int = 20,
    refit_every: int = 63,
    min_train: int = 750,
    kind: GarchKind = "gjr",
) -> dict[str, float]:
    """Out-of-sample check: GARCH vs. naive 20-day realized variance.

    At each refit date, forecast the average variance over the next `horizon` days using
    only data before that date, then score against realized squared returns with QLIKE
    (lower is better; robust to noise in the variance proxy).
    """
    r = log_returns(close).dropna().to_numpy()
    garch_loss: list[float] = []
    naive_loss: list[float] = []
    for t in range(min_train, len(r) - horizon + 1, refit_every):
        train = pd.Series(100 * r[max(0, t - MAX_OBS) : t])
        res = _fit(train, kind)
        fc = res.forecast(horizon=horizon, reindex=False)  # type: ignore[attr-defined]
        f_garch = float(np.mean(fc.variance.values[-1])) / 100**2
        f_naive = float(np.mean(r[t - 20 : t] ** 2))
        realized = float(np.mean(r[t : t + horizon] ** 2))
        for f, losses in ((f_garch, garch_loss), (f_naive, naive_loss)):
            f = max(f, 1e-12)
            losses.append(math.log(f) + realized / f)
    if not garch_loss:
        return {"n": 0}
    return {
        "n": float(len(garch_loss)),
        "qlike_garch": float(np.mean(garch_loss)),
        "qlike_naive": float(np.mean(naive_loss)),
    }
