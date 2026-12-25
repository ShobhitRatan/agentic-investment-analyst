"""Volatility outlook: will realized volatility over the next 21 sessions exceed today's 20-day vol?

Why this target: price direction showed no out-of-sample skill (AUC ~0.5, below "always up"),
but volatility clusters and mean-reverts, so its direction is genuinely predictable. In the
walk-forward study (scripts/evaluate_targets.py, 10 years, 15 stocks per market) this target
reached AUC ~0.77 and ~90% accuracy on the 20% most confident predictions, beating the naive
mean-reversion rule in every fold in both markets.

Every prediction is shipped with its *out-of-sample* reliability: how often the model was right
at that confidence level in walk-forward testing. That is the only confidence number we show.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_auc_score

from app.models.dataset import FEATURE_COLUMNS, model_features
from app.models.validation import walk_forward_splits

HORIZON = 21
SQRT_YEAR = math.sqrt(252)
MIN_FEATURE_SHARE = 0.8  # rows with more missing inputs are skipped (warm-up, recent listings)
RELIABILITY_EDGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)  # confidence = max(p, 1 - p)

PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def future_vol(close: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """Annualized realized vol of returns t+1 .. t+h. Used ONLY as a label."""
    r = np.log(close).diff()
    return pd.Series(r.rolling(horizon).std().shift(-horizon) * SQRT_YEAR, index=close.index)


def vol_rise_label(frame: pd.DataFrame, horizon: int = HORIZON) -> pd.Series:
    """1 = next-h-session realized vol above today's hv_20, 0 = below, NaN = unknown."""
    fut = future_vol(frame["close"], horizon)
    now = frame["hv_20"]
    label = (fut > now).astype(float)
    return label.where(fut.notna() & now.notna())


def naive_rule(frame: pd.DataFrame) -> pd.Series:
    """Mean reversion baseline: vol rises if the 20-day vol is below the 60-day vol."""
    return (frame["hv_20"] < frame["hv_60"]).astype(float)


@dataclass
class OutlookData:
    X: pd.DataFrame  # (date, ticker) index
    y: pd.Series
    naive: pd.Series


def build_outlook_data(frames: Mapping[str, pd.DataFrame], horizon: int = HORIZON) -> OutlookData:
    xs, ys, ns = [], [], []
    for sym, f in frames.items():
        idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(f.index), [sym] * len(f)], names=["date", "ticker"])
        xs.append(model_features(f).set_axis(idx))
        ys.append(pd.Series(vol_rise_label(f, horizon).to_numpy(), index=idx))
        ns.append(pd.Series(naive_rule(f).to_numpy(), index=idx))
    X = pd.concat(xs).sort_index()
    y = pd.concat(ys).reindex(X.index)
    naive = pd.concat(ns).reindex(X.index)
    keep = y.notna() & X.notna().mean(axis=1).ge(MIN_FEATURE_SHARE)
    return OutlookData(X=X[keep], y=y[keep].astype(int), naive=naive[keep])


def reliability_table(p: np.ndarray, y: np.ndarray) -> list[dict[str, float]]:
    """Accuracy of the predicted direction per confidence bucket (out-of-sample)."""
    conf = np.maximum(p, 1 - p)
    correct = (p >= 0.5).astype(int) == y
    rows = []
    for lo, hi in zip(RELIABILITY_EDGES[:-1], RELIABILITY_EDGES[1:], strict=True):
        m = (conf >= lo) & (conf < hi)
        if m.sum() >= 30:  # too few cases to quote an accuracy
            rows.append(
                {
                    "confidence_lo": lo,
                    "confidence_hi": min(hi, 1.0),
                    "n": int(m.sum()),
                    "accuracy": float(correct[m].mean()),
                }
            )
    return rows


@dataclass
class VolOutlookModel:
    estimator: Any
    horizon: int = HORIZON
    features: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    reliability: list[dict[str, float]] = field(default_factory=list)  # from walk-forward OOS

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """P(volatility rises over the next `horizon` sessions)."""
        p = self.estimator.predict_proba(X.reindex(columns=self.features))[:, 1]
        return pd.Series(p, index=X.index)

    def historical_accuracy(self, p: float) -> tuple[float | None, int]:
        """Out-of-sample accuracy (and case count) at this prediction's confidence level."""
        conf = max(p, 1 - p)
        for row in self.reliability:
            if row["confidence_lo"] <= conf < row["confidence_hi"] or (
                conf >= 1.0 and row["confidence_hi"] >= 1.0
            ):
                return row["accuracy"], int(row["n"])
        return None, 0


def fit_vol_outlook(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict[str, Any] | None = None,
    horizon: int = HORIZON,
    calibration_fraction: float = 0.2,
    calibrate: bool = False,
) -> VolOutlookModel:
    """Fit LightGBM on all given rows; optionally sigmoid-calibrate on the latest dates.

    Default: no separate calibration. In walk-forward tests (Dec 2026, 10 years, 15 stocks per
    market) the uncalibrated model was already well calibrated (accuracy at 90%+ confidence ~91%)
    and scored higher (US 0.701 vs 0.679 accuracy, IN 0.691 vs 0.661), because holding out the
    latest 20% for calibration costs the most relevant training data. The shown confidence is the
    out-of-sample reliability table anyway, not the raw probability. Chosen after comparing both
    on the same folds; re-check with scripts/evaluate_targets.py when the universe changes.
    """
    if not calibrate:
        return VolOutlookModel(
            estimator=LGBMClassifier(**{**PARAMS, **(params or {})}).fit(X, y), horizon=horizon
        )
    dates = X.index.get_level_values("date")
    udates = pd.DatetimeIndex(dates.unique()).sort_values()
    cut = int(len(udates) * (1 - calibration_fraction))
    fit_mask = dates < udates[max(cut - horizon, 1)]
    cal_mask = dates >= udates[min(cut, len(udates) - 1)]
    base = LGBMClassifier(**{**PARAMS, **(params or {})})
    if y[fit_mask].nunique() == 2 and y[cal_mask].nunique() == 2:
        base.fit(X[fit_mask], y[fit_mask])
        est: Any = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        est.fit(X[cal_mask], y[cal_mask])
    else:
        est = base.fit(X, y)
    return VolOutlookModel(estimator=est, horizon=horizon)


def evaluate_vol_outlook(
    data: OutlookData,
    n_splits: int = 5,
    params: dict[str, Any] | None = None,
    horizon: int = HORIZON,
    min_train: int = 252,
) -> dict[str, Any]:
    """Purged expanding walk-forward metrics, including per-fold comparison with both baselines."""
    X, y, naive = data.X, data.y, data.naive
    dates = X.index.get_level_values("date")
    folds = walk_forward_splits(pd.DatetimeIndex(dates.unique()), n_splits, horizon, min_train=min_train)
    ps, ts, ns, per_fold = [], [], [], []
    for fold in folds:
        tr, te = dates.isin(fold.train_dates), dates.isin(fold.test_dates)
        if tr.sum() < 300 or te.sum() < 50 or y[tr].nunique() < 2:
            continue
        model = fit_vol_outlook(X[tr], y[tr], params, horizon)
        p = model.predict(X[te]).to_numpy()
        t = y[te].to_numpy()
        nv = naive[te].to_numpy()
        majority = float(y[tr].mean() >= 0.5)
        acc = float(((p >= 0.5) == t).mean())
        per_fold.append(
            {
                "test_start": str(fold.test_dates[0].date()),
                "test_end": str(fold.test_dates[-1].date()),
                "n": int(len(t)),
                "accuracy": acc,
                "naive_accuracy": float((nv == t).mean()),
                "majority_accuracy": float((t == majority).mean()),
                "auc": float(roc_auc_score(t, p)) if len(np.unique(t)) == 2 else float("nan"),
            }
        )
        ps.append(p)
        ts.append(t)
        ns.append(nv)
    if not ps:
        return {"n": 0, "folds": []}
    p, t, nv = np.concatenate(ps), np.concatenate(ts), np.concatenate(ns)
    conf = np.maximum(p, 1 - p)
    top = conf >= np.quantile(conf, 0.8)
    correct = (p >= 0.5).astype(int) == t
    return {
        "n": int(len(t)),
        "base_rate": float(t.mean()),
        "accuracy": float(correct.mean()),
        "naive_accuracy": float((nv == t).mean()),
        "auc": float(roc_auc_score(t, p)),
        "top20_accuracy": float(correct[top].mean()),
        "top20_threshold": float(np.quantile(conf, 0.8)),
        "reliability": reliability_table(p, t),
        "folds": per_fold,
    }


MIN_AUC = 0.6


def vol_outlook_gate(metrics: dict[str, Any]) -> tuple[bool, str]:
    """Promote only with real, consistent skill over both baselines."""
    if metrics.get("n", 0) == 0:
        return False, "no out-of-sample predictions"
    if metrics["auc"] < MIN_AUC:
        return False, f"AUC {metrics['auc']:.3f} below {MIN_AUC}"
    if metrics["accuracy"] <= metrics["naive_accuracy"]:
        return False, (
            f"accuracy {metrics['accuracy']:.3f} does not beat the naive mean-reversion rule "
            f"{metrics['naive_accuracy']:.3f}"
        )
    folds = metrics["folds"]
    good = sum(1 for f in folds if f["accuracy"] > max(f["naive_accuracy"], f["majority_accuracy"]))
    if good * 2 <= len(folds):
        return False, f"beats both baselines in only {good} of {len(folds)} walk-forward periods"
    return True, "passed"
