"""Which prediction targets are actually predictable? Honest, out-of-sample comparison.

    python scripts/evaluate_targets.py --market US
    python scripts/evaluate_targets.py --market IN

For each candidate binary target, trains LightGBM on the scale-free FEATURE_COLUMNS with the same
purged expanding walk-forward splits as app.models.train, and reports out of sample:
  * accuracy vs. the best naive baseline (majority class, or a persistence rule for volatility),
  * ROC AUC (0.5 = no skill),
  * accuracy on the 20% of predictions the model is most confident about (selective accuracy),
  * calibration error (does "80% confident" mean right 80% of the time?).
Nothing here is promoted or used by the app; it is research to pick targets worth shipping.
"""

from __future__ import annotations

import argparse
import asyncio
import math
from collections.abc import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from app.config import get_settings
from app.data.markets import MarketCode
from app.models.dataset import FEATURE_COLUMNS, model_features
from app.models.train import load_feature_frames
from app.models.validation import walk_forward_splits

PARAMS = {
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
SQRT_YEAR = math.sqrt(252)


def future_vol(close: pd.Series, h: int) -> pd.Series:
    """Annualized realized vol of the next h daily returns (t+1 .. t+h). Label only."""
    r = np.log(close).diff()
    return r.rolling(h).std().shift(-h) * SQRT_YEAR


def fwd_ret(close: pd.Series, h: int) -> pd.Series:
    return np.log(close.shift(-h) / close)


# target name -> (horizon, label(frame) -> Series[0/1/NaN], naive(frame) -> Series[0/1] or None)
Target = tuple[int, Callable[[pd.DataFrame], pd.Series], Callable[[pd.DataFrame], pd.Series] | None]


def _binary(cond: pd.Series, valid: pd.Series) -> pd.Series:
    return cond.astype(float).where(valid)


TARGETS: dict[str, Target] = {
    # direction: will the price be higher in h sessions?
    "up_21d": (21, lambda f: _binary(fwd_ret(f["close"], 21) > 0, fwd_ret(f["close"], 21).notna()), None),
    "up_63d": (63, lambda f: _binary(fwd_ret(f["close"], 63) > 0, fwd_ret(f["close"], 63).notna()), None),
    # volatility: will the next month be a high-volatility month for this stock?
    # high = above the stock's own trailing 1-year median of 20-day vol (known at t)
    "high_vol_next_21d": (
        21,
        lambda f: _binary(
            future_vol(f["close"], 21) > f["hv_20"].rolling(252, min_periods=126).median(),
            future_vol(f["close"], 21).notna() & f["hv_20"].rolling(252, min_periods=126).median().notna(),
        ),
        # persistence: next month is high-vol if this month is
        lambda f: (f["hv_20"] > f["hv_20"].rolling(252, min_periods=126).median()).astype(float),
    ),
    # volatility direction: will realized vol over the next month exceed the current 20-day vol?
    "vol_rises_next_21d": (
        21,
        lambda f: _binary(
            future_vol(f["close"], 21) > f["hv_20"],
            future_vol(f["close"], 21).notna() & f["hv_20"].notna(),
        ),
        # mean reversion: vol rises if it is below its 60-day level
        lambda f: (f["hv_20"] < f["hv_60"]).astype(float),
    ),
    # big move: will |21-day return| exceed 1 expected standard move (sigma * sqrt(21/252))?
    "big_move_21d": (
        21,
        lambda f: _binary(
            fwd_ret(f["close"], 21).abs() > f["hv_60"] * math.sqrt(21 / 252),
            fwd_ret(f["close"], 21).notna() & f["hv_60"].notna(),
        ),
        None,
    ),
}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of P(class 1)."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def evaluate(
    frames: dict[str, pd.DataFrame], name: str, target: Target, n_splits: int = 5
) -> dict[str, float]:
    h, label_fn, naive_fn = target
    xs, ys, ns = [], [], []
    for sym, f in frames.items():
        X = model_features(f)
        y = label_fn(f)
        naive = naive_fn(f) if naive_fn else pd.Series(np.nan, index=f.index)
        idx = pd.MultiIndex.from_arrays([f.index, [sym] * len(f)], names=["date", "ticker"])
        xs.append(X.set_axis(idx))
        ys.append(pd.Series(y.to_numpy(), index=idx))
        ns.append(pd.Series(naive.to_numpy(), index=idx))
    X = pd.concat(xs).sort_index()
    y = pd.concat(ys).reindex(X.index)
    naive = pd.concat(ns).reindex(X.index)
    keep = y.notna() & X.notna().mean(axis=1).ge(0.8)
    X, y, naive = X[keep], y[keep].astype(int), naive[keep]
    dates = X.index.get_level_values("date")
    folds = walk_forward_splits(pd.DatetimeIndex(dates.unique()), n_splits, h, min_train=252)

    probs, truth, naive_pred, majority = [], [], [], []
    fold_acc = []
    for fold in folds:
        tr, te = dates.isin(fold.train_dates), dates.isin(fold.test_dates)
        if tr.sum() < 500 or te.sum() < 50 or y[tr].nunique() < 2:
            continue
        model = LGBMClassifier(**PARAMS).fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        probs.append(p)
        truth.append(y[te].to_numpy())
        naive_pred.append(naive[te].to_numpy())
        majority.append(np.full(te.sum(), int(y[tr].mean() >= 0.5)))
        fold_acc.append(float(((p >= 0.5) == y[te].to_numpy()).mean()))
    p = np.concatenate(probs)
    t = np.concatenate(truth)
    nv = np.concatenate(naive_pred)
    mj = np.concatenate(majority)
    pred = (p >= 0.5).astype(int)
    conf = np.abs(p - 0.5)
    top = conf >= np.quantile(conf, 0.8)
    out = {
        "n": float(len(t)),
        "base_rate": float(t.mean()),
        "accuracy": float((pred == t).mean()),
        "majority_acc": float((mj == t).mean()),
        "naive_acc": float((nv == t).mean()) if not np.isnan(nv).all() else float("nan"),
        "auc": float(roc_auc_score(t, p)),
        "top20_accuracy": float((pred[top] == t[top]).mean()),
        "ece": ece(t, p),
        "folds_beating_majority": float(
            sum(
                a > m
                for a, m in zip(
                    fold_acc,
                    [float((x == y_).mean()) for x, y_ in zip(majority, truth, strict=True)],
                    strict=True,
                )
            )
        ),
        "folds": float(len(fold_acc)),
    }
    return out


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", choices=["US", "IN"], default="US")
    args = parser.parse_args()
    settings = get_settings()
    market = MarketCode(args.market)
    universe = settings.train_universe_us if market == MarketCode.US else settings.train_universe_in
    frames = await load_feature_frames(universe, market, "10y", settings)
    print(f"{market.value}: {len(frames)} tickers, features: {len(FEATURE_COLUMNS)}")
    header = (
        f"{'target':22} {'acc':>6} {'naive':>6} {'major':>6} {'AUC':>6} {'top20%':>7} {'ECE':>6} "
        f"{'folds>maj':>9} {'base':>5}"
    )
    print(header)
    for name, target in TARGETS.items():
        r = evaluate(frames, name, target)
        print(
            f"{name:22} {r['accuracy']:6.3f} {r['naive_acc']:6.3f} {r['majority_acc']:6.3f} {r['auc']:6.3f} "
            f"{r['top20_accuracy']:7.3f} {r['ece']:6.3f} "
            f"{int(r['folds_beating_majority'])}/{int(r['folds']):<7} {r['base_rate']:5.2f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
