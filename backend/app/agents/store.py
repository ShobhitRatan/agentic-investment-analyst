"""Persistent store for analysis runs and per-ticker reports (SQLite file or Postgres).

Runs used to live only in memory, so a server restart (including every `uvicorn --reload`)
lost them and the UI's results disappeared. Every run is now written here: a row when it starts,
each ticker's report as soon as it finishes, and the full event log when the run ends. A run that
was still in progress when the server stopped is marked failed ("interrupted") on the next start.

All calls are synchronous and quick; the run manager calls them via `asyncio.to_thread`.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from app.db import Database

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


STALE_AFTER = timedelta(minutes=10)  # longer than a hosted request can run


class RunStore:
    def __init__(self, target: Path | str) -> None:
        self.db = Database(target, SCHEMA)

    def close(self) -> None:
        self.db.close()

    # --- writes -------------------------------------------------------------------------------

    def save_run(self, run: dict[str, Any]) -> None:
        """Insert or replace a run row. `run` holds JSON-ready values (see AnalysisRun.to_record)."""
        self.db.execute(
            """INSERT INTO runs (run_id, created_at, finished_at, status, request, symbols, errors,
                                 portfolio, events)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (run_id) DO UPDATE SET
                   finished_at = excluded.finished_at, status = excluded.status,
                   errors = excluded.errors, portfolio = excluded.portfolio, events = excluded.events""",
            run["run_id"],
            run["created_at"],
            run["finished_at"],
            run["status"],
            json.dumps(run["request"]),
            json.dumps(run["symbols"]),
            json.dumps(run["errors"]),
            json.dumps(run["portfolio"]) if run["portfolio"] is not None else None,
            json.dumps(run["events"]),
        )

    def claim(self, run_id: str) -> bool:
        """Take a queued run; only one caller ever gets True."""
        sql = "UPDATE runs SET status = 'running' WHERE run_id = ? AND status = 'queued'"
        return self.db.execute(sql, run_id) == 1

    def save_report(self, run_id: str, symbol: str, analyzed_at: str, report: dict[str, Any]) -> None:
        self.db.execute(
            """INSERT INTO reports (run_id, symbol, analyzed_at, report) VALUES (?, ?, ?, ?)
               ON CONFLICT (run_id, symbol) DO UPDATE SET
                   analyzed_at = excluded.analyzed_at, report = excluded.report""",
            run_id,
            symbol,
            analyzed_at,
            json.dumps(report),
        )

    def mark_interrupted(self, started_before: datetime | None = None) -> int:
        """Fail unfinished runs that can never finish: all of them after a restart of the only
        server, or only those created before a time when several servers share the database."""
        rows = self.db.query("SELECT run_id, created_at, errors FROM runs WHERE finished_at IS NULL")
        if started_before is not None:
            rows = [r for r in rows if datetime.fromisoformat(r["created_at"]) < started_before]
        return self.db.write(
            "UPDATE runs SET status = 'failed', finished_at = created_at, errors = ? WHERE run_id = ?",
            [(json.dumps(json.loads(r["errors"]) | {"_run": INTERRUPTED}), r["run_id"]) for r in rows],
        )

    def prune(self, keep_runs: int) -> None:
        """Keep the newest `keep_runs` runs, plus any run that holds a ticker's latest report."""
        self.db.execute(
            """DELETE FROM runs WHERE run_id NOT IN (
                   SELECT run_id FROM runs ORDER BY created_at DESC LIMIT ?)
               AND run_id NOT IN (
                   SELECT r.run_id FROM reports r
                   WHERE r.analyzed_at = (
                       SELECT MAX(analyzed_at) FROM reports x WHERE x.symbol = r.symbol))""",
            keep_runs,
        )
        self.db.execute("DELETE FROM reports WHERE run_id NOT IN (SELECT run_id FROM runs)")

    # --- reads --------------------------------------------------------------------------------

    def load_run(self, run_id: str) -> dict[str, Any] | None:
        found = self.db.query("SELECT * FROM runs WHERE run_id = ?", run_id)
        if not found:
            return None
        row = found[0]
        reports = self.db.query("SELECT symbol, report FROM reports WHERE run_id = ?", run_id)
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

    def latest_written(self, symbol: str, horizon: str, risk_profile: str) -> dict[str, Any] | None:
        """The newest report of this stock whose summary a model wrote, for the same settings."""
        rows = self.db.query(
            "SELECT report FROM reports WHERE symbol = ? "
            "AND report LIKE ? AND report LIKE ? AND report LIKE ? ORDER BY analyzed_at DESC LIMIT 1",
            symbol,
            '%"narrative_source": "llm"%',
            f'%"horizon": "{horizon}"%',
            f'%"risk_profile": "{risk_profile}"%',
        )
        return json.loads(rows[0]["report"]) if rows else None

    def latest_summary(self, symbol: str) -> tuple[str, str] | None:
        """(date, text) of the newest summary a model wrote about this stock, for any settings."""
        rows = self.db.query(
            "SELECT report FROM reports WHERE symbol = ? AND report LIKE ? ORDER BY analyzed_at DESC LIMIT 1",
            symbol,
            '%"narrative_source": "llm"%',
        )
        report = json.loads(rows[0]["report"]) if rows else {}
        return (report["as_of"], report["ai_summary"]) if report.get("ai_summary") else None

    def awaiting_summary(self, since: str) -> list[str]:
        """Stocks analyzed since then without any summary written by a model since then."""
        rows = self.db.query(
            "SELECT symbol, MIN(analyzed_at) AS oldest FROM reports WHERE analyzed_at >= ? AND symbol NOT IN "
            "(SELECT symbol FROM reports WHERE analyzed_at >= ? AND report LIKE ?) "
            "GROUP BY symbol ORDER BY oldest",
            since,
            since,
            '%"narrative_source": "llm"%',
        )
        return [r["symbol"] for r in rows]

    def analyzed(self, since: str) -> list[str]:
        """Stocks with a report since then, newest first."""
        rows = self.db.query(
            "SELECT symbol, MAX(analyzed_at) AS newest FROM reports WHERE analyzed_at >= ? "
            "GROUP BY symbol ORDER BY newest DESC",
            since,
        )
        return [r["symbol"] for r in rows]

    def latest_reports(self, symbols: list[str]) -> dict[str, tuple[str, str, dict[str, Any]]]:
        """symbol -> (run_id, analyzed_at, report) for the most recent report of each symbol."""
        out: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for symbol in symbols:
            rows = self.db.query(
                """SELECT run_id, analyzed_at, report FROM reports WHERE symbol = ?
                   ORDER BY analyzed_at DESC LIMIT 1""",
                symbol,
            )
            if rows:
                out[symbol] = (rows[0]["run_id"], rows[0]["analyzed_at"], json.loads(rows[0]["report"]))
        return out
