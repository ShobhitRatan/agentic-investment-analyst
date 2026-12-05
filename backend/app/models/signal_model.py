"""Buy / hold / sell classifier: LightGBM + probability calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import balanced_accuracy_score, log_loss, precision_score

from app.models.labels import CLASSES

SIGNAL_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


@dataclass
class SignalModel:
    estimator: Any  # fitted LGBMClassifier or CalibratedClassifierCV
    features: list[str]
    horizon: int
    calibrated: bool
    class_prior: dict[str, float] = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = np.asarray(self.estimator.predict_proba(X[self.features]), dtype=float)
        out = pd.DataFrame(0.0, index=X.index, columns=list(CLASSES))
        for j, cls in enumerate(self.estimator.classes_):
            out[CLASSES[int(cls)]] = raw[:, j]
        return out.div(out.sum(axis=1), axis=0)


def fit_signal_model(
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int,
    params: dict[str, Any] | None = None,
    calibration_fraction: float = 0.2,
) -> SignalModel:
    """Fit on the earlier dates, calibrate on the latest ones (purged by `horizon`)."""
    mask = y.notna()
    X, y = X[mask], y[mask].astype(int)
    dates = X.index.get_level_values("date")
    udates = pd.DatetimeIndex(dates.unique()).sort_values()
    cut = int(len(udates) * (1 - calibration_fraction))
    fit_mask = dates < udates[max(cut - horizon, 1)]
    cal_mask = dates >= udates[min(cut, len(udates) - 1)]

    base = LGBMClassifier(**{**SIGNAL_PARAMS, **(params or {})})
    can_calibrate = y[fit_mask].nunique() == len(CLASSES) and y[cal_mask].nunique() == len(CLASSES)
    if can_calibrate:
        base.fit(X[fit_mask], y[fit_mask])
        estimator: Any = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        estimator.fit(X[cal_mask], y[cal_mask])
    else:  # too little data per class for a separate calibration set
        estimator = base.fit(X, y)
    prior = y.value_counts(normalize=True)
    return SignalModel(
        estimator=estimator,
        features=list(X.columns),
        horizon=horizon,
        calibrated=can_calibrate,
        class_prior={CLASSES[cls]: float(prior.get(cls, 0.0)) for cls in range(len(CLASSES))},
    )


def multiclass_brier(y: np.ndarray, probs: np.ndarray) -> float:
    onehot = np.eye(len(CLASSES))[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def signal_metrics(
    y: pd.Series,
    probs: pd.DataFrame,
    fwd_return: pd.Series,
    prior: dict[str, float] | pd.DataFrame,
) -> dict[str, Any]:
    """Out-of-sample quality of probabilities and of the implied trades.

    `prior` is the baseline forecast (training class frequencies): one dict for all rows,
    or a frame with one row per prediction when folds have different priors.
    """
    y_arr = y.astype(int).to_numpy()
    p = probs[list(CLASSES)].to_numpy()
    pred = p.argmax(axis=1)
    if isinstance(prior, pd.DataFrame):
        prior_p = prior[list(CLASSES)].to_numpy()
    else:
        prior_p = np.tile([prior.get(c, 0.0) for c in CLASSES], (len(y_arr), 1))
    brier = multiclass_brier(y_arr, p)
    brier_base = multiclass_brier(y_arr, prior_p)
    fwd = fwd_return.to_numpy()
    buy, sell = pred == 2, pred == 0
    precision = precision_score(y_arr, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "n": int(len(y_arr)),
        "brier": brier,
        "brier_baseline": brier_base,
        "brier_skill": 1 - brier / brier_base if brier_base > 0 else 0.0,
        "log_loss": float(log_loss(y_arr, np.clip(p, 1e-9, 1), labels=[0, 1, 2])),
        "balanced_accuracy": float(balanced_accuracy_score(y_arr, pred)),
        "precision": {c: float(v) for c, v in zip(CLASSES, precision, strict=True)},
        "share_predicted": {c: float(np.mean(pred == i)) for i, c in enumerate(CLASSES)},
        # Average forward log return after a buy call, minus the unconditional average
        "buy_edge": float(fwd[buy].mean() - fwd.mean()) if buy.any() else 0.0,
        "sell_edge": float(fwd.mean() - fwd[sell].mean()) if sell.any() else 0.0,
        "buy_hit_rate": float(np.mean(fwd[buy] > 0)) if buy.any() else 0.0,
    }
