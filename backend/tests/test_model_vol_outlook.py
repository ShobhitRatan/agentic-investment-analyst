import numpy as np
import pandas as pd
import pytest

from app.features.service import build_features
from app.models.vol_outlook import (
    VolOutlookModel,
    build_outlook_data,
    evaluate_vol_outlook,
    fit_vol_outlook,
    future_vol,
    reliability_table,
    vol_outlook_gate,
    vol_rise_label,
)


def garch_like_frames(n_tickers: int = 3, n_days: int = 1300, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Prices with volatility clustering (GARCH(1,1)), so volatility direction is learnable."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n_days)
    out = {}
    bench = None
    for i in range(n_tickers):
        omega, alpha, beta = 2e-6, 0.10, 0.88
        var = np.empty(n_days)
        r = np.empty(n_days)
        var[0] = omega / (1 - alpha - beta)
        for t in range(n_days):
            if t:
                var[t] = omega + alpha * r[t - 1] ** 2 + beta * var[t - 1]
            r[t] = rng.normal(0.0003, np.sqrt(var[t]))
        close = 100 * np.exp(np.cumsum(r))
        o = close * (1 + rng.normal(0, 0.002, n_days))
        frame = pd.DataFrame(
            {
                "open": o,
                "high": np.maximum(o, close) * 1.005,
                "low": np.minimum(o, close) * 0.995,
                "close": close,
                "volume": 1e6,
            },
            index=idx,
        )
        if bench is None:
            bench = frame["close"]
        vix = pd.Series(15 + 5 * np.sin(np.arange(n_days) / 40), index=idx)
        out[f"T{i}"] = build_features(frame, bench, vix)
    return out


def test_label_uses_only_future_returns() -> None:
    idx = pd.bdate_range("2024-01-01", periods=80)
    calm = np.full(40, 0.001)
    wild = np.tile([0.03, -0.03], 20)
    close = pd.Series(100 * np.exp(np.cumsum(np.concatenate([calm, wild]))), index=idx)
    fut = future_vol(close, 21)
    assert fut.iloc[-21:].isna().all()  # the last 21 rows have no future yet
    frame = pd.DataFrame({"close": close, "hv_20": pd.Series(0.05, index=idx)})
    y = vol_rise_label(frame, 21)
    assert y.iloc[30] == 1.0  # calm today, wild in the next 21 sessions
    assert y.iloc[-21:].isna().all()


def test_reliability_table_and_lookup() -> None:
    p = np.array([0.95] * 50 + [0.55] * 50)
    y = np.array([1] * 45 + [0] * 5 + [1] * 25 + [0] * 25)
    table = reliability_table(p, y)
    by_lo = {row["confidence_lo"]: row for row in table}
    assert by_lo[0.9]["accuracy"] == pytest.approx(0.9) and by_lo[0.9]["n"] == 50
    assert by_lo[0.5]["accuracy"] == pytest.approx(0.5)
    model = VolOutlookModel(estimator=None, reliability=table)
    assert model.historical_accuracy(0.96) == (pytest.approx(0.9), 50)
    assert model.historical_accuracy(0.04)[0] == pytest.approx(0.9)  # confident "ease" call
    assert model.historical_accuracy(0.75) == (None, 0)  # no out-of-sample cases at that confidence


GOOD_FOLD = {"accuracy": 0.7, "naive_accuracy": 0.65, "majority_accuracy": 0.5}
GOOD = {"n": 1000, "auc": 0.76, "accuracy": 0.7, "naive_accuracy": 0.66, "folds": [GOOD_FOLD] * 5}


@pytest.mark.parametrize(
    ("metrics", "ok"),
    [
        (GOOD, True),
        ({**GOOD, "auc": 0.55}, False),
        ({**GOOD, "accuracy": 0.65}, False),  # no better than the mean-reversion rule
        (
            {
                **GOOD,
                "folds": [
                    GOOD_FOLD,
                    GOOD_FOLD,
                    {**GOOD_FOLD, "accuracy": 0.6},
                    {**GOOD_FOLD, "accuracy": 0.6},
                ],
            },
            False,
        ),
        ({"n": 0}, False),
    ],
)
def test_gate(metrics: dict, ok: bool) -> None:  # type: ignore[type-arg]
    assert vol_outlook_gate(metrics)[0] is ok


def test_clustered_volatility_is_learned_out_of_sample() -> None:
    data = build_outlook_data(garch_like_frames())
    metrics = evaluate_vol_outlook(data, n_splits=3, params={"n_estimators": 60})
    assert metrics["n"] > 500 and len(metrics["folds"]) == 3
    assert metrics["auc"] > 0.6  # volatility clustering is predictable
    assert metrics["reliability"] and all(0 <= r["accuracy"] <= 1 for r in metrics["reliability"])
    model = fit_vol_outlook(data.X, data.y, {"n_estimators": 60})
    p = model.predict(data.X.iloc[-5:])
    assert ((p >= 0) & (p <= 1)).all()
