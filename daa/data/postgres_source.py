"""Postgres adapter (optional, ``pip install -e ".[postgres]"``).

Defence in depth on top of the SQL guard: every connection starts with
``default_transaction_read_only=on`` and a server-side ``statement_timeout``, and the
session is opened read-only. Production deployments should additionally connect as
a role that has only ``SELECT`` on the intended schema.
"""

from __future__ import annotations

from typing import Any

from daa.data.base import GuardedSource
from daa.ports import QueryError


class PostgresSource(GuardedSource):
    dialect = "postgres"

    def __init__(self, dsn: str, timeout_s: float = 10.0) -> None:
        super().__init__(timeout_s)
        self._dsn = dsn

    def _execute(self, sql: str, max_rows: int) -> tuple[list[str], list[tuple[Any, ...]]]:
        try:
            import psycopg
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise QueryError("Postgres support needs the 'postgres' extra (psycopg)") from e

        timeout_ms = int(self.timeout_s * 1000)
        try:
            with psycopg.connect(
                self._dsn,
                options=f"-c default_transaction_read_only=on -c statement_timeout={timeout_ms}",
                connect_timeout=10,
            ) as con:
                con.read_only = True
                with con.cursor() as cur:
                    cur.execute(sql)  # the guard has already rewritten/validated this
                    columns = [d.name for d in (cur.description or [])]
                    rows = cur.fetchmany(max_rows)
                con.rollback()
                return columns, rows
        except psycopg.errors.QueryCanceled as e:
            raise QueryError(f"query exceeded the {self.timeout_s:g}s statement timeout") from e
        except psycopg.Error as e:
            raise QueryError(str(e).strip().splitlines()[0]) from e

    def _list_tables(self) -> list[str]:
        _, rows = self._execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY table_name",
            10_000,
        )
        return [str(r[0]) for r in rows]
