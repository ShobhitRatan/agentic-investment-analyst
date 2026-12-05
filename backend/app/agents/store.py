"""Persistent store for analysis runs and per-ticker reports (SQLite).

Runs used to live only in memory, so a server restart (including every `uvicorn --reload`)
lost them and the UI's results disappeared. Every run is now written here: a row when it starts,
each ticker's report as soon as it finishes, and the full event log when the run ends. A run that
was still in progress when the server stopped is marked failed ("interrupted") on the next start.

All calls are synchronous and quick; the run manager calls them via `asyncio.to_thread`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    finished_at TEXT,
    status      TEXT NOT NULL,
    request     TEXT NOT NULL,
    symbols     TEXT NOT NULL,
    errors      TEXT NOT NULL DEFAULT '{}',
    portfolio   TEXT,
    events      TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS reports (
    run_id      TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    analyzed_at TEXT NOT NULL,
    report      TEXT NOT NULL,
    PRIMARY KEY (run_id, symbol)
);
CREATE INDEX IF NOT EXISTS reports_by_symbol ON reports (symbol, analyzed_at);
"""

INTERRUPTED = "interrupted: the server stopped before this run finished"


class RunStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # --- writes -------------------------------------------------------------------------------

    def save_run(self, run: dict[str, Any]) -> None:
        """Insert or replace a run row. `run` holds JSON-ready values (see AnalysisRun.to_record)."""
        with self._lock, self._db:
            self._db.execute(
                """INSERT INTO runs (run_id, created_at, finished_at, status, request, symbols, errors,
                                     portfolio, events)
                   VALUES (:run_id, :created_at, :finished_at, :status, :request, :symbols, :errors,
                           :portfolio, :events)
                   ON CONFLICT (run_id) DO UPDATE SET
                       finished_at = excluded.finished_at, status = excluded.status,
                       errors = excluded.errors, portfolio = excluded.portfolio, events = excluded.events""",
                {
                    "run_id": run["run_id"],
                    "created_at": run["created_at"],
                    "finished_at": run["finished_at"],
                    "status": run["status"],
                    "request": json.dumps(run["request"]),
                    "symbols": json.dumps(run["symbols"]),
                    "errors": json.dumps(run["errors"]),
                    "portfolio": json.dumps(run["portfolio"]) if run["portfolio"] is not None else None,
                    "events": json.dumps(run["events"]),
                },
            )

    def save_report(self, run_id: str, symbol: str, analyzed_at: str, report: dict[str, Any]) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO reports (run_id, symbol, analyzed_at, report) VALUES (?, ?, ?, ?)",
                (run_id, symbol, analyzed_at, json.dumps(report)),
            )

    def mark_interrupted(self) -> int:
        """Runs left queued/running by a previous server process can never finish: fail them."""
        with self._lock, self._db:
            rows = self._db.execute("SELECT run_id, errors FROM runs WHERE finished_at IS NULL").fetchall()
            for row in rows:
                errors = json.loads(row["errors"]) | {"_run": INTERRUPTED}
                self._db.execute(
                    "UPDATE runs SET status = 'failed', finished_at = created_at, errors = ? "
                    "WHERE run_id = ?",
                    (json.dumps(errors), row["run_id"]),
                )
            return len(rows)

    def prune(self, keep_runs: int) -> None:
        """Keep the newest `keep_runs` runs, plus any run that holds a ticker's latest report."""
        with self._lock, self._db:
            self._db.execute(
                """DELETE FROM runs WHERE run_id NOT IN (
                       SELECT run_id FROM runs ORDER BY created_at DESC LIMIT ?)
                   AND run_id NOT IN (
                       SELECT r.run_id FROM reports r
                       WHERE r.analyzed_at = (
                           SELECT MAX(analyzed_at) FROM reports x WHERE x.symbol = r.symbol))""",
                (keep_runs,),
            )
            self._db.execute("DELETE FROM reports WHERE run_id NOT IN (SELECT run_id FROM runs)")

    # --- reads --------------------------------------------------------------------------------

    def load_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            reports = self._db.execute(
                "SELECT symbol, report FROM reports WHERE run_id = ?", (run_id,)
            ).fetchall()
        return {
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "finished_at": row["finished_at"],
            "status": row["status"],
            "request": json.loads(row["request"]),
            "symbols": json.loads(row["symbols"]),
            "errors": json.loads(row["errors"]),
            "portfolio": json.loads(row["portfolio"]) if row["portfolio"] else None,
            "events": json.loads(row["events"]),
            "reports": {r["symbol"]: json.loads(r["report"]) for r in reports},
        }

    def latest_reports(self, symbols: list[str]) -> dict[str, tuple[str, str, dict[str, Any]]]:
        """symbol -> (run_id, analyzed_at, report) for the most recent report of each symbol."""
        out: dict[str, tuple[str, str, dict[str, Any]]] = {}
        with self._lock:
            for symbol in symbols:
                row = self._db.execute(
                    """SELECT run_id, analyzed_at, report FROM reports WHERE symbol = ?
                       ORDER BY analyzed_at DESC LIMIT 1""",
                    (symbol,),
                ).fetchone()
                if row is not None:
                    out[symbol] = (row["run_id"], row["analyzed_at"], json.loads(row["report"]))
        return out
