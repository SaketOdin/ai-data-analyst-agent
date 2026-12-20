"""DuckDB adapter: CSV ingestion + guarded, read-only analytical queries.

Uploaded CSVs are loaded once into a per-dataset DuckDB file (schema inferred by
DuckDB's CSV sniffer over the whole file). Every model query then opens a fresh
``read_only`` connection with external access disabled and the configuration
locked, so even a statement that slipped past the guard could not write, read
local files, or load extensions. The statement timeout is enforced with
``connection.interrupt()`` from a timer thread.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import duckdb

from daa.data.base import GuardedSource, quote_ident, safe_identifier
from daa.ports import QueryError

_READ_ONLY_CONFIG = {"enable_external_access": "false", "lock_configuration": "true"}


def ingest_csvs(db_path: Path, files: dict[str, Path]) -> list[str]:
    """Create one table per CSV in a new DuckDB file. Returns the table names.

    ``files`` maps a desired table name (sanitised here) to the CSV path. This is the
    only code path that opens the database for writing, and it uses *our* SQL with the
    file path passed as a bound parameter, never model input.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    con = duckdb.connect(str(db_path))
    try:
        for raw_name, csv_path in files.items():
            name = safe_identifier(raw_name)
            if name in created:
                name = f"{name}_{len(created)}"
            con.execute(
                f"CREATE TABLE {quote_ident(name)} AS SELECT * FROM read_csv(?, header = true, sample_size = -1)",
                [str(csv_path)],
            )
            created.append(name)
    finally:
        con.close()
    return created


class DuckDBSource(GuardedSource):
    dialect = "duckdb"

    def __init__(self, db_path: Path, timeout_s: float = 10.0) -> None:
        super().__init__(timeout_s)
        self.db_path = db_path

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path), read_only=True, config=dict(_READ_ONLY_CONFIG))

    def _execute(self, sql: str, max_rows: int) -> tuple[list[str], list[tuple[Any, ...]]]:
        con = self._connect()
        timed_out = threading.Event()

        def _interrupt() -> None:
            timed_out.set()
            con.interrupt()

        timer = threading.Timer(self.timeout_s, _interrupt)
        timer.start()
        try:
            cur = con.execute(sql)
            columns = [d[0] for d in (cur.description or [])]
            rows = cur.fetchmany(max_rows)
            return columns, rows
        except duckdb.InterruptException as e:
            raise QueryError(f"query exceeded the {self.timeout_s:g}s statement timeout") from e
        except duckdb.Error as e:
            if timed_out.is_set():
                raise QueryError(f"query exceeded the {self.timeout_s:g}s statement timeout") from e
            raise QueryError(str(e).splitlines()[0]) from e
        finally:
            timer.cancel()
            con.close()

    def _list_tables(self) -> list[str]:
        cols, rows = self._execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' ORDER BY table_name",
            10_000,
        )
        return [str(r[0]) for r in rows]
