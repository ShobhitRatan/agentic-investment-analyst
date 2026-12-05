import numpy as np
import pandas as pd
import pytest
from arch.univariate import GARCH, ConstantMean, Normal

from app.models.regime_model import fit_regime_model, regime_inputs
from app.models.volatility_model import evaluate_garch, garch_forecast


def simulated_garch_close(n: int = 2000, seed: int = 3) -> pd.Series:
    model = ConstantMean(None, volatility=GARCH(1, 0, 1), distribution=Normal(seed=seed))
    sim = model.simulate([0.03, 0.05, 0.10, 0.85], nobs=n)  # mu, omega, alpha, beta (in %)
    returns = sim["data"].to_numpy() / 100
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(returns)), index=idx)


def test_garch_recovers_persistence_and_mean_reverts() -> None:
    close = simulated_garch_close()
    fc = garch_forecast(close, horizon=252, kind="garch")
    assert fc.persistence == pytest.approx(0.95, abs=0.04)
    assert fc.long_run_vol is not None
    # true long-run daily var = 0.05 / (1 - 0.95) = 1 (%^2) -> 15.9% annualized
    assert fc.long_run_vol == pytest.approx(0.159, abs=0.05)
    ts = fc.term_structure
    assert len(ts) == 252
    assert abs(ts[-1] - fc.long_run_vol) < abs(ts[0] - fc.long_run_vol) + 1e-9
    assert fc.average_vol(1) == pytest.approx(ts[0])


def test_garch_beats_naive_on_garch_data() -> None:
    result = evaluate_garch(simulated_garch_close(), refit_every=126, kind="garch")
    assert result["n"] >= 8
    assert result["qlike_garch"] < result["qlike_naive"]


def test_garch_needs_enough_history() -> None:
    with pytest.raises(ValueError, match="at least"):
        garch_forecast(simulated_garch_close(100))


def two_regime_close(seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = np.concatenate([rng.normal(0, 0.005, 300), rng.normal(0, 0.03, 300), rng.normal(0, 0.005, 300)])
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2018-01-01", periods=900))


def test_hmm_finds_high_vol_regime() -> None:
    close = two_regime_close()
    model = fit_regime_model(close)
    X = regime_inputs(close)
    probs = model.filtered_probabilities(X)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    state = probs.idxmax(axis=1)
    calm = state[(X.index > close.index[50]) & (X.index < close.index[290])]
    stormy = state[(X.index > close.index[340]) & (X.index < close.index[590])]
    assert (stormy == "high").mean() > 0.8
    assert (calm != "high").mean() > 0.9


def test_hmm_filter_has_no_lookahead() -> None:
    """Filtered P(state_t) must not change when data after t is removed."""
    close = two_regime_close(1)
    model = fit_regime_model(close)
    X = regime_inputs(close)
    full = model.filtered_probabilities(X)
    for cut in (50, 320, 700):
        partial = model.filtered_probabilities(X.iloc[:cut])
        pd.testing.assert_frame_equal(full.iloc[:cut], partial)
