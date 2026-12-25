from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data.markets import MarketCode
from app.features.service import build_features
from app.models.registry import OOS_PREDICTIONS_FILE, ModelNotFoundError, ModelRegistry
from app.models.train import TrainingConfig, growth_gate, signal_gate, train_market


def test_registry_roundtrip_and_promotion(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "models", tmp_path / "reports")
    with pytest.raises(ModelNotFoundError):
        reg.load("US", "signal")
    v1 = reg.save("US", "signal", {"w": 1}, {"brier_skill": 0.01}, {"tickers": ["AAPL"]})
    assert reg.current_version("US", "signal") is None  # saving does not promote
    reg.promote("US", "signal", v1)
    model, version = reg.load("US", "signal")
    assert model == {"w": 1} and version == v1
    assert reg.record("US", "signal")["metrics"]["brier_skill"] == 0.01
    assert (tmp_path / "reports" / f"US_signal_{v1}.json").exists()
    v2 = reg.save("US", "signal", {"w": 2}, {}, {})
    assert v2 != v1 and reg.current_version("US", "signal") == v1
    with pytest.raises(ModelNotFoundError):
        reg.load("IN", "signal")  # markets are separate


POS = {"brier_skill": 0.01, "buy_edge": 0.002}
NEG = {"brier_skill": -0.01, "buy_edge": 0.002}
NO_BUYS = {"brier_skill": 0.01, "buy_edge": float("nan")}
GOOD = {"n": 100, "brier_skill": 0.02, "buy_edge": 0.003, "folds": [POS, POS, NEG]}


@pytest.mark.parametrize(
    ("metrics", "current", "ok"),
    [
        (GOOD, None, True),
        ({**GOOD, "brier_skill": -0.01}, None, False),
        ({**GOOD, "buy_edge": -0.001}, None, False),
        (GOOD, {"brier_skill": 0.05}, False),  # existing model is clearly better
        (GOOD, {"brier_skill": 0.022}, True),  # within tolerance
        ({"n": 0}, None, False),
        # backtest after costs must beat buy-and-hold
        (
            {**GOOD, "backtest": {"tickers": 3, "cost_bps": 5, "ml_sharpe_mean": 0.9, "bh_sharpe_mean": 0.7}},
            None,
            True,
        ),
        (
            {**GOOD, "backtest": {"tickers": 3, "cost_bps": 5, "ml_sharpe_mean": 0.6, "bh_sharpe_mean": 0.7}},
            None,
            False,
        ),
        ({**GOOD, "backtest": {"tickers": 0}}, None, False),
        # the edge must show up in a majority of walk-forward periods, not just on average
        ({**GOOD, "folds": [POS, NEG, NEG]}, None, False),
        ({**GOOD, "folds": [POS, POS, NEG, NEG]}, None, False),  # a tie is not a majority
        ({**GOOD, "folds": [POS, POS, NO_BUYS]}, None, True),
        ({**GOOD, "folds": [POS, NO_BUYS, NO_BUYS]}, None, False),  # no buy calls: not positive
        ({**GOOD, "folds": []}, None, False),
    ],
)
def test_signal_gate(metrics: dict, current: dict | None, ok: bool) -> None:  # type: ignore[type-arg]
    assert signal_gate(metrics, current)[0] is ok


def test_growth_gate() -> None:
    assert growth_gate({"21": {"pinball_skill_mean": 0.01, "coverage_10_90": 0.8}})[0]
    assert not growth_gate({"21": {"pinball_skill_mean": -0.01, "coverage_10_90": 0.8}})[0]
    assert not growth_gate({"21": {"pinball_skill_mean": 0.01, "coverage_10_90": 0.4}})[0]
    assert not growth_gate({})[0]


def random_walk_frames(n_tickers: int = 3, n_days: int = 1100) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2016-01-01", periods=n_days)

    def ohlcv(sigma: float) -> pd.DataFrame:
        c = 100 * np.exp(np.cumsum(rng.normal(0.0003, sigma / np.sqrt(252), n_days)))
        o = c * (1 + rng.normal(0, 0.002, n_days))
        return pd.DataFrame(
            {
                "open": o,
                "high": np.maximum(o, c) * 1.01,
                "low": np.minimum(o, c) * 0.99,
                "close": c,
                "volume": 1e6,
            },
            index=idx,
        )

    bench = ohlcv(0.15)["close"]
    vix = pd.Series(15 + 5 * np.sin(np.arange(n_days) / 50), index=idx)
    return {f"T{i}": build_features(ohlcv(0.2 + 0.1 * i), bench, vix) for i in range(n_tickers)}


def test_random_walk_models_are_saved_but_not_promoted(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "models", tmp_path / "reports")
    cfg = TrainingConfig(
        n_splits=3,
        signal_params={"n_estimators": 40},
        growth_params={"n_estimators": 40},
        vol_outlook_params={"n_estimators": 40},
        garch_eval_tickers=1,
    )
    report = train_market(MarketCode.US, random_walk_frames(), reg, cfg)
    # Nothing to learn in a random walk: the gate must refuse to promote
    assert report["signal"]["promoted"] is False
    assert report["growth"]["promoted"] is False
    assert reg.current_version("US", "signal") is None
    assert report["signal"]["metrics"]["n"] > 0 and len(report["signal"]["metrics"]["folds"]) == 3
    assert set(report["growth"]["metrics"]) >= {"21", "63"}
    assert list(tmp_path.joinpath("reports").glob("US_training_*.json"))
    model, _ = reg.load("US", "signal", report["signal"]["version"])  # still saved for inspection
    assert model.horizon == 21
    # Phase 4: out-of-sample predictions are saved and backtested net of costs
    bt = report["signal"]["metrics"]["backtest"]
    assert bt["tickers"] == 3 and bt["cost_bps"] == 5.0
    assert set(bt["per_ticker"]) == {"T0", "T1", "T2"}
    version = report["signal"]["version"]
    assert reg.latest_version("US", "signal") == version
    oos = reg.load_frame("US", "signal", version, OOS_PREDICTIONS_FILE)
    assert list(oos.columns) == ["sell", "hold", "buy"]
    assert oos.index.names == ["date", "ticker"]
    # predictions cover the whole test period, including the last rows that have no label yet
    last_date = max(f.index[-1] for f in random_walk_frames().values())
    assert oos.index.get_level_values("date").max() == last_date


def test_unbacktested_promoted_model_is_demoted_when_gate_fails(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "models", tmp_path / "reports")
    # a model promoted before Phase 4: good Brier skill, but no backtest metrics
    old = reg.save("US", "signal", {"w": 0}, {"n": 100, "brier_skill": -0.5, "buy_edge": 0.01}, {})
    reg.promote("US", "signal", old)
    cfg = TrainingConfig(
        n_splits=3,
        signal_params={"n_estimators": 40},
        growth_params={"n_estimators": 40},
        vol_outlook_params={"n_estimators": 40},
        garch_eval_tickers=1,
    )
    report = train_market(MarketCode.US, random_walk_frames(), reg, cfg)
    assert report["signal"]["promoted"] is False
    assert "demoted" in report["signal"]["gate"]
    assert reg.current_version("US", "signal") is None
    assert (tmp_path / "models" / "US" / "signal" / old).exists()  # kept for inspection
    reg.demote("US", "signal")  # idempotent
