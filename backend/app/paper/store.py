"""SQLite record of paper-trading decisions, forecasts and headlines.

Decisions and forecasts are append-only (INSERT OR IGNORE): once written for a date they are never
changed, so the track record cannot be improved after the fact.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.config import Settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    market TEXT NOT NULL, as_of TEXT NOT NULL, symbol TEXT NOT NULL,
    strategy TEXT NOT NULL, version TEXT NOT NULL,
    target REAL NOT NULL, recorded_at TEXT NOT NULL,
    PRIMARY KEY (market, as_of, symbol, strategy, version)
);
CREATE TABLE IF NOT EXISTS vol_forecasts (
    market TEXT NOT NULL, as_of TEXT NOT NULL, symbol TEXT NOT NULL,
    version TEXT NOT NULL, p_rise REAL NOT NULL, recorded_at TEXT NOT NULL,
    outcome INTEGER,
    PRIMARY KEY (market, as_of, symbol)
);
CREATE TABLE IF NOT EXISTS headlines (
    symbol TEXT NOT NULL, title TEXT NOT NULL, market TEXT NOT NULL,
    publisher TEXT, url TEXT, published_at TEXT, first_seen TEXT NOT NULL,
    score REAL, labels TEXT,
    PRIMARY KEY (symbol, title)
);
CREATE INDEX IF NOT EXISTS headlines_unlabeled ON headlines (score, published_at);
CREATE TABLE IF NOT EXISTS agents (
    market TEXT NOT NULL, version TEXT NOT NULL,
    role TEXT NOT NULL,            -- champion | challenger | retired
    since TEXT NOT NULL,           -- first date it could decide
    note TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (market, version)
);
CREATE TABLE IF NOT EXISTS performance (
    market TEXT NOT NULL, strategy TEXT NOT NULL, version TEXT NOT NULL, date TEXT NOT NULL,
    net REAL NOT NULL, position REAL NOT NULL,
    PRIMARY KEY (market, strategy, version, date)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, market TEXT NOT NULL, finished_at TEXT NOT NULL, note TEXT NOT NULL
);
"""


class PaperStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30)
        self.db.row_factory = sqlite3.Row
        with self.db:
            self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def query(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.execute(sql, args)]

    def write(self, sql: str, rows: Iterable[tuple[Any, ...]]) -> int:
        """Run one statement for many rows in a single transaction; returns the rows changed."""
        with self.db:
            return self.db.executemany(sql, list(rows)).rowcount

    # --- agents -------------------------------------------------------------------------------

    def agents(self, market: str) -> list[dict[str, Any]]:
        """Champion first, then challengers, oldest first."""
        return self.query(
            "SELECT * FROM agents WHERE market = ? AND role != 'retired' ORDER BY role, since, version",
            market,
        )

    def set_role(self, market: str, version: str, role: str, since: str, note: str = "") -> None:
        self.write(
            "INSERT INTO agents VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (market, version) DO UPDATE SET role = excluded.role, note = excluded.note",
            [(market, version, role, since, note)],
        )


def open_store(settings: Settings) -> PaperStore:
    return PaperStore(settings.data_dir / "paper.sqlite")
