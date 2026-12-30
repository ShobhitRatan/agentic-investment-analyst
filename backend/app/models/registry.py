"""Versioned model storage with a promotion pointer.

Layout:
    <model_dir>/<market>/<name>/<version>/model.joblib   (binary, gitignored)
    <model_dir>/<market>/<name>/<version>/metrics.json
    <model_dir>/<market>/<name>/CURRENT                  (promoted version id)
    <reports_dir>/<market>_<name>_<version>.json         (metrics + metadata, committed)
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

OOS_PREDICTIONS_FILE = "oos_predictions.parquet"  # walk-forward predictions saved per signal version


class ModelNotFoundError(LookupError):
    pass


class ModelRegistry:
    def __init__(self, root: Path, reports_dir: Path | None = None) -> None:
        self.root = root
        self.reports_dir = reports_dir

    def _dir(self, market: str, name: str) -> Path:
        return self.root / market / name

    def save(self, market: str, name: str, model: Any, metrics: dict[str, Any], meta: dict[str, Any]) -> str:
        version = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        path = self._dir(market, name) / version
        path.mkdir(parents=True, exist_ok=False)
        joblib.dump(model, path / "model.joblib")
        record = {"market": market, "name": name, "version": version, "metrics": metrics, **meta}
        text = json.dumps(record, indent=2, default=str)
        (path / "metrics.json").write_text(text, encoding="utf-8")
        if self.reports_dir is not None:
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            (self.reports_dir / f"{market}_{name}_{version}.json").write_text(text, encoding="utf-8")
        return version

    def file(self, market: str, name: str, version: str, filename: str) -> Path:
        return self._dir(market, name) / version / filename

    def has(self, market: str, name: str, version: str) -> bool:
        return self.file(market, name, version, "model.joblib").exists()

    def restore(
        self,
        market: str,
        name: str,
        version: str,
        model: Any,
        record: dict[str, Any],
        files: dict[str, bytes],
    ) -> None:
        """Save a version trained on another computer. The model is written last: it marks a full copy."""
        path = self._dir(market, name) / version
        path.mkdir(parents=True, exist_ok=True)
        for filename, content in files.items():
            (path / filename).write_bytes(content)
        (path / "metrics.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        part = path / "model.part"
        joblib.dump(model, part)
        part.replace(path / "model.joblib")

    def promote(self, market: str, name: str, version: str) -> None:
        if not (self._dir(market, name) / version / "model.joblib").exists():
            raise ModelNotFoundError(f"{market}/{name}/{version} does not exist")
        (self._dir(market, name) / "CURRENT").write_text(version, encoding="utf-8")

    def demote(self, market: str, name: str) -> None:
        """Remove the promoted pointer; saved versions are kept for inspection."""
        (self._dir(market, name) / "CURRENT").unlink(missing_ok=True)

    def current_version(self, market: str, name: str) -> str | None:
        pointer = self._dir(market, name) / "CURRENT"
        return pointer.read_text(encoding="utf-8").strip() if pointer.exists() else None

    def latest_version(self, market: str, name: str) -> str | None:
        """Most recently saved version, promoted or not (version ids sort by time)."""
        base = self._dir(market, name)
        versions = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []
        return versions[-1] if versions else None

    def save_frame(self, market: str, name: str, version: str, filename: str, frame: pd.DataFrame) -> None:
        """Store a data artifact (e.g. out-of-sample predictions) next to a model version."""
        path = self._dir(market, name) / version
        if not path.exists():
            raise ModelNotFoundError(f"{market}/{name}/{version} does not exist")
        frame.to_parquet(path / filename)

    def load_frame(self, market: str, name: str, version: str, filename: str) -> pd.DataFrame:
        path = self._dir(market, name) / version / filename
        if not path.exists():
            raise ModelNotFoundError(f"{market}/{name}/{version} has no {filename}")
        return pd.read_parquet(path)

    def record(self, market: str, name: str, version: str | None = None) -> dict[str, Any]:
        version = version or self.current_version(market, name)
        if version is None:
            raise ModelNotFoundError(f"No promoted {name} model for market {market}")
        path = self._dir(market, name) / version / "metrics.json"
        if not path.exists():
            raise ModelNotFoundError(f"{market}/{name}/{version} has no metrics")
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data

    def load(self, market: str, name: str, version: str | None = None) -> tuple[Any, str]:
        version = version or self.current_version(market, name)
        if version is None:
            raise ModelNotFoundError(
                f"No promoted {name} model for market {market}. "
                f"Train one: python -m app.models.train --market {market}"
            )
        path = self._dir(market, name) / version / "model.joblib"
        if not path.exists():
            raise ModelNotFoundError(f"{market}/{name}/{version} is missing its model file")
        return joblib.load(path), version
