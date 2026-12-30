"""Record of paper-trading decisions, forecasts and headlines.

Decisions and forecasts are append-only (ON CONFLICT DO NOTHING): once written for a date they are never
changed, so the track record cannot be improved after the fact.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import Database

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    market TEXT NOT NULL, as_of TEXT NOT NULL, symbol TEXT NOT NULL,
    strategy TEXT NOT NULL, version TEXT NOT NULL,
    target DOUBLE PRECISION NOT NULL, recorded_at TEXT NOT NULL,
    PRIMARY KEY (market, as_of, symbol, strategy, version)
);
CREATE TABLE IF NOT EXISTS vol_forecasts (
    market TEXT NOT NULL, as_of TEXT NOT NULL, symbol TEXT NOT NULL,
    version TEXT NOT NULL, p_rise DOUBLE PRECISION NOT NULL, recorded_at TEXT NOT NULL,
    outcome INTEGER,
    PRIMARY KEY (market, as_of, symbol)
);
CREATE TABLE IF NOT EXISTS headlines (
    symbol TEXT NOT NULL, title TEXT NOT NULL, market TEXT NOT NULL,
    publisher TEXT, url TEXT, published_at TEXT, first_seen TEXT NOT NULL,
    score DOUBLE PRECISION, labels TEXT,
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
    net DOUBLE PRECISION NOT NULL, position DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (market, strategy, version, date)
);
CREATE TABLE IF NOT EXISTS rankings (
    market TEXT NOT NULL, as_of TEXT NOT NULL, recorded_at TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (market, as_of)
);
CREATE TABLE IF NOT EXISTS portfolio_tests (market TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS shared_models (  -- see app/paper/models.py
    market TEXT NOT NULL, name TEXT NOT NULL, version TEXT NOT NULL,
    promoted INTEGER NOT NULL, weights BYTEA NOT NULL, metrics TEXT NOT NULL, frame BYTEA,
    PRIMARY KEY (market, name, version)
);
CREATE TABLE IF NOT EXISTS training_claims (
    market TEXT NOT NULL, name TEXT NOT NULL, claimed_at TEXT NOT NULL, computer TEXT NOT NULL,
    PRIMARY KEY (market, name)
);
CREATE TABLE IF NOT EXISTS job_runs (
    id {identity}, market TEXT NOT NULL, finished_at TEXT NOT NULL, note TEXT NOT NULL
);
"""


class PaperStore(Database):
    def __init__(self, target: Path | str) -> None:
        super().__init__(target, SCHEMA)

    # --- headlines ----------------------------------------------------------------------------

    def headline_scores(self, symbol: str) -> dict[str, float]:
        """title -> score (-1..1, average of the sentiment models) for this stock's labeled news."""
        rows = self.query("SELECT title, score FROM headlines WHERE symbol = ? AND score IS NOT NULL", symbol)
        return {r["title"]: r["score"] for r in rows}

    # --- portfolios ---------------------------------------------------------------------------

    def save_ranking(self, market: str, as_of: str, ranking: dict[str, Any]) -> None:
        """Append-only, like decisions."""
        self.execute(
            "INSERT INTO rankings VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
            market, as_of, datetime.now(UTC).isoformat(timespec="seconds"), json.dumps(ranking),
        )  # fmt: skip

    def latest_ranking(self, market: str) -> dict[str, Any] | None:
        rows = self.query(
            "SELECT as_of, payload FROM rankings WHERE market = ? ORDER BY as_of DESC LIMIT 1", market
        )
        return {"as_of": rows[0]["as_of"], **json.loads(rows[0]["payload"])} if rows else None

    def save_portfolio_test(self, market: str, result: dict[str, Any]) -> None:
        self.execute(
            "INSERT INTO portfolio_tests VALUES (?, ?) "
            "ON CONFLICT (market) DO UPDATE SET payload = excluded.payload",
            market, json.dumps(result),
        )  # fmt: skip

    def portfolio_test(self, market: str) -> dict[str, Any] | None:
        rows = self.query("SELECT payload FROM portfolio_tests WHERE market = ?", market)
        return json.loads(rows[0]["payload"]) if rows else None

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
    """The shared database if one is configured, else a local file."""
    url = settings.paper_database_url or settings.database_url
    return PaperStore(url or settings.data_dir / "paper.sqlite")
