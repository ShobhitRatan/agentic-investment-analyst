"""Signal classifier and growth projector on data with a planted, learnable pattern."""

import math

import numpy as np
import pandas as pd
import pytest

from app.models.growth_model import (
    blend,
    fit_growth_model,
    gbm_quantiles,
    growth_metrics,
    to_cagr,
)
from app.models.labels import CLASSES
from app.models.signal_model import fit_signal_model, multiclass_brier, signal_metrics

FAST = {"n_estimators": 80}


def planted_panel(n_days: int = 600, n_tickers: int = 4, seed: int = 0):  # type: ignore[no-untyped-def]
    """Feature x0 drives the label; x1 is noise."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    idx = pd.MultiIndex.from_product([dates, [f"T{i}" for i in range(n_tickers)]], names=["date", "ticker"])
    X = pd.DataFrame({"x0": rng.normal(size=len(idx)), "x1": rng.normal(size=len(idx))}, index=idx)
    fwd = 0.03 * X["x0"] + rng.normal(0, 0.01, len(idx))
    y = pd.Series(np.where(fwd > 0.015, 2, np.where(fwd < -0.015, 0, 1)), index=idx, dtype=float)
    return X, y, fwd


def split(X: pd.DataFrame, frac: float = 0.7):  # type: ignore[no-untyped-def]
    dates = X.index.get_level_values("date")
    cut = dates.unique()[int(len(dates.unique()) * frac)]
    return dates < cut, dates >= cut


def test_signal_model_learns_planted_pattern() -> None:
    X, y, fwd = planted_panel()
    train, test = split(X)
    model = fit_signal_model(X[train], y[train], horizon=5, params=FAST)
    assert model.calibrated
    probs = model.predict_proba(X[test])
    assert list(probs.columns) == list(CLASSES)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    m = signal_metrics(y[test], probs, fwd[test], model.class_prior)
    assert m["balanced_accuracy"] > 0.7
    assert m["brier_skill"] > 0.3
    assert m["buy_edge"] > 0 and m["sell_edge"] > 0


def test_signal_model_on_noise_has_no_skill() -> None:
    X, y, fwd = planted_panel(seed=1)
    X["x0"] = np.random.default_rng(9).normal(size=len(X))  # break the pattern
    train, test = split(X)
    model = fit_signal_model(X[train], y[train], horizon=5, params=FAST)
    m = signal_metrics(y[test], model.predict_proba(X[test]), fwd[test], model.class_prior)
    assert m["brier_skill"] < 0.02


def test_multiclass_brier_hand_computed() -> None:
    y = np.array([2, 0])
    p = np.array([[0.1, 0.2, 0.7], [0.5, 0.5, 0.0]])
    # row 1: 0.01 + 0.04 + 0.09 = 0.14; row 2: 0.25 + 0.25 + 0 = 0.5
    assert multiclass_brier(y, p) == pytest.approx(0.32)


def test_growth_quantiles_are_calibrated_on_planted_data() -> None:
    X, _, fwd = planted_panel(n_days=800)
    train, test = split(X)
    model = fit_growth_model(X[train], {21: fwd[train]}, FAST, min_rows=100)
    pred = model.predict(X[test])[21]
    assert (pred["p10"] <= pred["p50"]).all() and (pred["p50"] <= pred["p90"]).all()
    m = growth_metrics(fwd[test], pred, fwd[train])
    assert m["pinball_skill_mean"] > 0.3
    assert 0.7 <= m["coverage_10_90"] <= 0.9


def test_growth_skips_horizons_without_enough_labels() -> None:
    X, _, fwd = planted_panel(n_days=100)
    model = fit_growth_model(X, {21: fwd, 252: fwd.where(fwd > 10)}, FAST, min_rows=50)
    assert model.horizons == [21]


def test_gbm_quantiles_hand_computed() -> None:
    # sigma 20%, mu 8%, 1 year: mean log return = 0.08 - 0.02 = 0.06, sd = 0.20
    p10, p50, p90 = gbm_quantiles(0.20, 0.08, 252)
    assert p50 == pytest.approx(0.06)
    assert p10 == pytest.approx(0.06 - 1.2815516 * 0.20, rel=1e-6)
    assert p90 == pytest.approx(0.06 + 1.2815516 * 0.20, rel=1e-6)


def test_blend_and_cagr() -> None:
    assert blend(None, [0.1, 0.2, 0.3], 0.5) == [0.1, 0.2, 0.3]
    assert blend([0.0, 0.4, 0.2], [0.2, 0.2, 0.2], 0.5) == pytest.approx([0.1, 0.2, 0.3])
    assert to_cagr(math.log(1.1), 252) == pytest.approx(0.10)
    assert to_cagr(math.log(1.1), 126) == pytest.approx(0.21)  # 10% in 6 months
