"""Volatility regimes with a 3-state Gaussian HMM.

hmmlearn's predict()/predict_proba() use the forward-backward algorithm, i.e. they look at
*future* observations to label the past. For trading that is look-ahead, so this module
uses its own forward filter: P(state_t | observations up to t).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal

from app.features.volatility import close_to_close_vol, log_returns

REGIME_STATES = ("low", "normal", "high")


def regime_inputs(close: pd.Series) -> pd.DataFrame:
    """Daily return (%) and log of 10-day realized vol; rows with NaN are dropped."""
    X = pd.DataFrame(
        {
            "ret_pct": 100 * log_returns(close),
            "log_vol_10": np.log(close_to_close_vol(close, 10)),
        }
    )
    return X.replace([np.inf, -np.inf], np.nan).dropna()


@dataclass
class RegimeModel:
    hmm: GaussianHMM
    order: list[int]  # hmm state ids sorted from lowest to highest volatility

    def filtered_probabilities(self, X: pd.DataFrame) -> pd.DataFrame:
        obs = X.to_numpy()
        log_b = np.column_stack(
            [
                multivariate_normal.logpdf(obs, mean=m, cov=c, allow_singular=True)
                for m, c in zip(self.hmm.means_, self.hmm.covars_, strict=True)
            ]
        )
        alpha = np.empty_like(log_b)
        prev = np.asarray(self.hmm.startprob_, dtype=float)
        trans = np.asarray(self.hmm.transmat_, dtype=float)
        for t in range(len(obs)):
            prior = prev if t == 0 else prev @ trans
            lik = np.exp(log_b[t] - log_b[t].max())
            post = prior * lik
            total = post.sum()
            post = post / total if total > 0 else np.full_like(post, 1 / len(post))
            alpha[t] = prev = post
        return pd.DataFrame(alpha[:, self.order], index=X.index, columns=list(REGIME_STATES))


def fit_regime_model(close: pd.Series, seed: int = 0) -> RegimeModel:
    X = regime_inputs(close)
    if len(X) < 120:
        raise ValueError(f"Regime model needs at least 120 observations, got {len(X)}")
    hmm = GaussianHMM(n_components=3, covariance_type="full", n_iter=200, random_state=seed, tol=1e-4)
    hmm.fit(X.to_numpy())
    order = [int(i) for i in np.argsort(hmm.means_[:, 1])]  # by mean log-vol
    return RegimeModel(hmm=hmm, order=order)


def current_regime(close: pd.Series) -> tuple[str, dict[str, float]]:
    model = fit_regime_model(close)
    probs = model.filtered_probabilities(regime_inputs(close)).iloc[-1]
    return str(probs.idxmax()), {str(k): float(v) for k, v in probs.items()}
