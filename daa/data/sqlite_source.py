"""SQLite adapter: read-only URI connection + query_only pragma + progress-handler timeout."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from daa.data.base import GuardedSource
from daa.ports import QueryError


class SQLiteSource(GuardedSource):
    dialect = "sqlite"

    def __init__(self, db_path: Path, timeout_s: float = 10.0) -> None:
        super().__init__(timeout_s)
        if not db_path.is_file():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        # mode=ro: the OS-level file handle is read-only; query_only blocks writes at the
        # SQL layer too. Extension loading is disabled by default in Python's sqlite3.
        con = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
        con.execute("PRAGMA query_only = ON")
        return con

    def _execute(self, sql: str, max_rows: int) -> tuple[list[str], list[tuple[Any, ...]]]:
        con = self._connect()
        deadline = time.monotonic() + self.timeout_s
        # Returning non-zero from the progress handler aborts the running statement.
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            cur = con.execute(sql)
            columns = [d[0] for d in (cur.description or [])]
            return columns, cur.fetchmany(max_rows)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e).lower():
                raise QueryError(f"query exceeded the {self.timeout_s:g}s statement timeout") from e
            raise QueryError(str(e)) from e
        except sqlite3.Error as e:
            raise QueryError(str(e)) from e
        finally:
            con.close()

    def _list_tables(self) -> list[str]:
        _, rows = self._execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name",
            10_000,
        )
        return [str(r[0]) for r in rows]
