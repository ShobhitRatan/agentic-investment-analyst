"""One small database interface: a local SQLite file, or Postgres when a URL is given.

SQL is written once in the subset both understand: `?` placeholders, ON CONFLICT upserts, and
{identity} in a schema for an auto-numbered primary key. Statements must not contain a literal `%`.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

IDLE_CHECK_SECONDS = 30  # hosted Postgres drops idle connections


class Database:
    """Thread-safe: one connection, used by one caller at a time."""

    def __init__(self, target: Path | str, schema: str) -> None:
        self.target = target
        self.postgres = isinstance(target, str)
        self._lock = threading.Lock()
        self._used = time.monotonic()
        if isinstance(target, Path):
            target.parent.mkdir(parents=True, exist_ok=True)
        self._db = self._connect()
        identity = "BIGINT GENERATED ALWAYS AS IDENTITY" if self.postgres else "INTEGER"
        schema = schema.replace("{identity}", f"{identity} PRIMARY KEY")
        if self.postgres:
            self._create_tables(schema)
        else:
            with self._db:
                self._db.executescript(schema)

    def _create_tables(self, schema: str) -> None:
        from psycopg.errors import InsufficientPrivilege

        try:
            with self._db:
                self._db.execute(schema)
        except InsufficientPrivilege:  # a login that may only write rows: fine if the tables exist
            tables = re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", schema)
            with self._db:
                found = [self._db.execute("SELECT to_regclass(?) AS t", (t,)).fetchone()["t"] for t in tables]
            if None in found:
                raise

    def _connect(self) -> Any:
        if not self.postgres:
            db = sqlite3.connect(str(self.target), timeout=30, check_same_thread=False)
            db.row_factory = sqlite3.Row
            return db
        import psycopg
        from psycopg.rows import dict_row

        # No prepared statements: the hosted connection pooler does not keep them.
        return _Postgres(
            psycopg.connect(
                str(self.target), row_factory=dict_row, prepare_threshold=None, connect_timeout=15
            )
        )

    def _ready(self) -> Any:
        """The connection, reopened if the server closed it while idle."""
        if self.postgres and time.monotonic() - self._used > IDLE_CHECK_SECONDS:
            try:
                with self._db:
                    self._db.execute("SELECT 1")
            except Exception:
                self._db.close()
                self._db = self._connect()
        self._used = time.monotonic()
        return self._db

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def query(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        with self._lock:
            db = self._ready()
            with db:
                return [dict(r) for r in db.execute(sql, args).fetchall()]

    def execute(self, sql: str, *args: Any) -> int:
        """Run one statement in its own transaction; returns the rows changed."""
        with self._lock:
            db = self._ready()
            with db:
                return int(db.execute(sql, args).rowcount)

    def write(self, sql: str, rows: Iterable[tuple[Any, ...]]) -> int:
        """Run one statement for many rows in a single transaction; returns the rows changed."""
        batch = list(rows)
        if not batch:
            return 0
        with self._lock:
            db = self._ready()
            with db:
                return int(db.executemany(sql, batch).rowcount)


class _Postgres:
    """The few sqlite3.Connection methods used above, for psycopg."""

    def __init__(self, conn: Any) -> None:
        self.conn = conn

    def __enter__(self) -> None:
        return None

    def __exit__(self, error: type[BaseException] | None, *_: object) -> None:
        if error is None:
            self.conn.commit()
        elif not self.conn.closed:
            self.conn.rollback()

    def execute(self, sql: str, args: Sequence[Any] = ()) -> Any:
        return self.conn.execute(sql.replace("?", "%s"), args or None)

    def executemany(self, sql: str, rows: Sequence[tuple[Any, ...]]) -> Any:
        cursor = self.conn.cursor()
        cursor.executemany(sql.replace("?", "%s"), rows)
        return cursor

    def close(self) -> None:
        self.conn.close()
