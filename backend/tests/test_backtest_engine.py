"""Backtest engine and metrics, checked against hand-computed numbers."""

import math

import numpy as np
import pandas as pd
import pytest

from app.backtest.engine import run_backtest
from app.backtest.metrics import compute_metrics

IDX = pd.bdate_range("2024-01-01", periods=5)
CLOSE = pd.Series([100.0, 110.0, 99.0, 99.0, 108.9], index=IDX)  # returns 0, +10%, -10%, 0, +10%


def test_signal_earns_from_next_session_and_pays_costs() -> None:
    target = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0], index=IDX)
    bt = run_backtest(CLOSE, target, round_trip_cost_bps=20)
    # held = target shifted 1 day: [0, 1, 1, 0, 0]
    assert bt.position.tolist() == [0, 1, 1, 0, 0]
    # 10 bps per side: entry on day 1, exit on day 3
    np.testing.assert_allclose(bt.costs.to_numpy(), [0, 0.001, 0, 0.001, 0])
    np.testing.assert_allclose(bt.returns.to_numpy(), [0, 0.099, -0.1, -0.001, 0])
    assert bt.metrics.total_return == pytest.approx(1.099 * 0.9 * 0.999 - 1)
    assert bt.metrics.cost_drag == pytest.approx(0.002)
    assert bt.metrics.trades == 1


def test_trade_ledger_includes_both_costs() -> None:
    target = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0], index=IDX)
    (trade,) = run_backtest(CLOSE, target, round_trip_cost_bps=20).trades
    assert trade.entry_date == IDX[0] and trade.entry_price == 100
    assert trade.exit_date == IDX[2] and trade.exit_price == 99
    assert trade.days_held == 2
    assert trade.return_pct == pytest.approx(1.099 * 0.9 * 0.999 - 1)


def test_open_trade_has_no_exit_date() -> None:
    (trade,) = run_backtest(CLOSE, pd.Series(1.0, index=IDX), 0).trades
    assert trade.exit_date is None
    assert trade.return_pct == pytest.approx(108.9 / 100 - 1)


def test_longer_lag_delays_the_position() -> None:
    target = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0], index=IDX)
    bt = run_backtest(CLOSE, target, 0, lag=2)
    assert bt.position.tolist() == [0, 0, 1, 1, 0]
    np.testing.assert_allclose(bt.returns.to_numpy(), [0, 0, -0.1, 0, 0])


def test_same_day_execution_is_refused() -> None:
    with pytest.raises(ValueError, match="lag"):
        run_backtest(CLOSE, pd.Series(1.0, index=IDX), 0, lag=0)


def test_long_only_clips_shorts_and_fills_gaps() -> None:
    target = pd.Series([-1.0, np.nan, 2.0, 0.5, 0.0], index=IDX)
    bt = run_backtest(CLOSE, target, 0)
    assert bt.position.tolist() == [0, 0, 0, 1, 0.5]
    assert run_backtest(CLOSE, target, 0, allow_short=True).position.tolist() == [0, -1, 0, 1, 0.5]


def test_metrics_constant_return() -> None:
    r = pd.Series(0.001, index=pd.bdate_range("2024-01-01", periods=252))
    m = compute_metrics(r)
    assert m.total_return == pytest.approx(1.001**252 - 1)
    assert m.cagr == pytest.approx(1.001**252 - 1)  # exactly one year
    assert m.sharpe is None and m.volatility == pytest.approx(0, abs=1e-12)
    assert m.max_drawdown == 0 and m.calmar is None


def test_metrics_drawdown() -> None:
    r = pd.Series([0.2, -0.25, 0.1 / 0.9])  # equity 1.2 -> 0.9 -> 1.0
    m = compute_metrics(r)
    assert m.max_drawdown == pytest.approx(0.9 / 1.2 - 1)
    assert m.max_drawdown_days == 2


def test_metrics_sharpe_and_sortino_hand_computed() -> None:
    m = compute_metrics(pd.Series([0.02, -0.01]))
    annual = math.sqrt(252)
    # mean 0.005; sample std 0.0212132; downside RMS sqrt(mean([0, 1e-4])) = 0.0070711
    assert m.sharpe == pytest.approx(0.005 / np.std([0.02, -0.01], ddof=1) * annual)
    assert m.sortino == pytest.approx(0.005 / math.sqrt(0.5e-4) * annual)


def test_metrics_risk_free_lowers_sharpe() -> None:
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 500))
    assert compute_metrics(r, risk_free=0.05).sharpe < compute_metrics(r).sharpe  # type: ignore[operator]


def test_metrics_turnover_exposure_trades() -> None:
    idx = pd.bdate_range("2024-01-01", periods=252)
    pos = pd.Series(0.0, index=idx)
    pos.iloc[10:21] = 1.0  # one 11-day trade in a year
    m = compute_metrics(pd.Series(0.0, index=idx), pos)
    assert m.turnover == pytest.approx(2.0)  # in + out
    assert m.trades == 1
    assert m.exposure == pytest.approx(11 / 252)
