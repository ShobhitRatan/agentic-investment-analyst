import json
import pickle
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hyperopt")

from app.models.train import TrainingConfig, load_tuned_params, tuned_params_path
from app.models.tune import (
    BROAD_SPACE,
    Dim,
    StudySpec,
    adoption,
    broad_space,
    narrow_space,
    prepare_data,
    run_study,
    snapshot_path,
)
from tests.test_model_vol_outlook import garch_like_frames


def test_narrow_space_follows_the_best_trials_and_stays_inside_the_broad_range() -> None:
    rng = np.random.default_rng(0)
    results = []
    for _ in range(1000):
        lr = float(np.exp(rng.uniform(np.log(0.003), np.log(0.3))))
        weight = "balanced" if rng.random() < 0.5 else None
        # best near learning_rate 0.01 and always without class weights
        results.append((-abs(np.log(lr / 0.01)) - (weight is not None) * 10, {"lr": lr, "cw": weight}))
    broad = {"lr": Dim(0.003, 0.3, log=True), "cw": Dim(choices=("balanced", None))}
    narrow = narrow_space(broad, results)
    assert 0.003 <= narrow["lr"].lo < 0.01 < narrow["lr"].hi < 0.03
    assert narrow["cw"].choices == (None,)


def test_decode_clips_and_rounds() -> None:
    assert Dim(3, 64, log=True, integer=True).decode(64.4) == 64
    assert Dim(3, 64, log=True, integer=True).decode(7.6) == 8


@pytest.mark.parametrize("model", ["signal", "growth", "vol_outlook"])
def test_search_never_sees_the_holdout(model: str) -> None:
    frames = garch_like_frames(n_days=2500)
    data = prepare_data(model, frames, TrainingConfig())
    dates = next(iter(frames.values())).index
    assert data.search and data.holdout
    for s in data.search:
        horizon = int(s.group or 21)
        start = min(
            h.X_test.index.get_level_values("date").min() for h in data.holdout if h.group == s.group
        )
        last_row = s.X_test.index.get_level_values("date").max()
        # the label of the last search row ends before the first holdout date
        assert dates.get_loc(last_row) + horizon < dates.get_loc(start)


def test_adoption_needs_a_win_in_every_holdout_period() -> None:
    default = {"score": 0.10, "by_period": {3: 0.10, 4: 0.10}}
    assert adoption(0.1, 0.2, default, {"score": 0.12, "by_period": {3: 0.11, 4: 0.13}})[0]
    assert not adoption(0.1, 0.2, default, {"score": 0.12, "by_period": {3: 0.09, 4: 0.15}})[0]
    assert not adoption(0.1, 0.2, default, {"score": 0.09, "by_period": {3: 0.09, 4: 0.09}})[0]
    assert not adoption(0.1, 0.1, default, {"score": 0.12, "by_period": {3: 0.11, 4: 0.13}})[0]


def test_study_runs_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small = {**BROAD_SPACE, "n_estimators": Dim(5, 20, log=True, integer=True)}
    monkeypatch.setattr("app.models.tune.BROAD_SPACE", small)
    monkeypatch.setattr("app.models.tune.CHECKPOINT_EVERY", 3)
    snapshot = snapshot_path(tmp_path / "tuning", "r1", "US")
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(pickle.dumps((garch_like_frames(), TrainingConfig())))

    def spec(run_id: str, broad: int, narrow: int) -> StudySpec:
        dirs = tmp_path / "tuning", tmp_path / "logs"
        return StudySpec(run_id, "US", "vol_outlook", broad, narrow, 1, 1, *dirs)

    run_study(spec("r1", 3, 0))  # stands in for an interrupted run
    result = run_study(spec("r1", 6, 3))
    assert result["trials"] == 9 and result["failed"] == 0
    assert set(result["params"]) == set(broad_space("vol_outlook"))
    log = (tmp_path / "logs" / "r1" / "US_vol_outlook.log").read_text(encoding="utf-8")
    assert "resuming after 3 completed trials" in log
    assert "broad    6/6" in log and "narrow    3/3" in log and "adopted=" in log
    # uninterrupted run gives the same trials
    other = snapshot_path(tmp_path / "tuning", "r2", "US")
    other.parent.mkdir()
    other.write_bytes(snapshot.read_bytes())
    assert run_study(spec("r2", 6, 3))["params"] == result["params"]


def test_training_loads_only_adopted_params(tmp_path: Path) -> None:
    for model, adopted in (("signal", False), ("growth", True)):
        tuned_params_path(tmp_path, "US", model).write_text(
            json.dumps({"adopted": adopted, "params": {"num_leaves": 7}}), encoding="utf-8"
        )
    assert load_tuned_params(tmp_path, "US") == {"growth": {"num_leaves": 7}}
    assert load_tuned_params(tmp_path, "IN") == {}
