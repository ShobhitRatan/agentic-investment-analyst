"""Saved screens. A table of its own, so other jobs keep working on a database that lacks it."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from app.config import Settings
from app.db import Database
from app.schemas.screen import Screen

SCHEMA = """
CREATE TABLE IF NOT EXISTS screens (
    symbol TEXT NOT NULL, screened_at TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (symbol, screened_at)
);
"""


class ScreenStore:
    def __init__(self, settings: Settings) -> None:
        target: Path | str = (
            settings.paper_database_url or settings.database_url or settings.data_dir / "screens.sqlite"
        )
        self.db = Database(target, SCHEMA)

    def close(self) -> None:
        self.db.close()

    def save(self, screen: Screen) -> None:
        self.db.execute(
            "INSERT INTO screens VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
            screen.symbol, screen.screened_at.isoformat(timespec="seconds"), screen.model_dump_json(),
        )  # fmt: skip

    def latest(self, symbols: Iterable[str]) -> dict[str, Screen]:
        out = {}
        for symbol in symbols:
            rows = self.db.query(
                "SELECT payload FROM screens WHERE symbol = ? ORDER BY screened_at DESC LIMIT 1", symbol
            )
            if rows:
                out[symbol] = Screen.model_validate_json(rows[0]["payload"])
        return out
