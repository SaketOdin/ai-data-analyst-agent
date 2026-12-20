"""Shared plumbing for the SQL data-source adapters."""

from __future__ import annotations

import datetime as dt
import math
import re
import time
from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any

import pandas as pd

from daa.data.sql_guard import guard_sql
from daa.domain import QueryResult
from daa.ports import QueryError


def json_safe(value: Any) -> Any:
    """Convert a DB value into something JSON-serialisable and stable for the model."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, bytes | bytearray | memoryview):
        return f"<{len(bytes(value))} bytes>"
    if hasattr(value, "item"):  # numpy scalar
        return json_safe(value.item())
    return str(value)


_IDENT_RE = re.compile(r"[^a-z0-9_]+")


def safe_identifier(name: str) -> str:
    """Turn a file name into a SQL-friendly table name (``Sales Data.csv`` -> ``sales_data``)."""
    base = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if base.lower().endswith((".csv", ".tsv", ".txt")):
        base = base.rsplit(".", 1)[0]
    ident = _IDENT_RE.sub("_", base.lower()).strip("_") or "data"
    if not ident[0].isalpha():
        ident = f"t_{ident}"
    return ident[:63]


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class GuardedSource(ABC):
    """Template: guard -> execute with timeout -> cap rows -> JSON-safe values."""

    dialect: str = "duckdb"

    def __init__(self, timeout_s: float) -> None:
        self.timeout_s = timeout_s
        self._tables: list[str] | None = None

    # --- adapter hooks -------------------------------------------------------
    @abstractmethod
    def _execute(self, sql: str, max_rows: int) -> tuple[list[str], list[tuple[Any, ...]]]:
        """Run on a read-only connection with the statement timeout; fetch at most
        ``max_rows`` rows. Raise QueryError on failure."""

    @abstractmethod
    def _list_tables(self) -> list[str]: ...

    # --- public API (DataSource port) ------------------------------------------
    def tables(self) -> list[str]:
        if self._tables is None:
            self._tables = self._list_tables()
        return list(self._tables)

    def query(self, sql: str, *, max_rows: int) -> QueryResult:
        guarded = guard_sql(sql, dialect=self.dialect, allowed_tables=self.tables(), max_rows=max_rows)
        start = time.perf_counter()
        columns, raw = self._execute(guarded.sql, max_rows + 1)
        truncated = len(raw) > max_rows
        rows = [[json_safe(v) for v in r] for r in raw[:max_rows]]
        return QueryResult(
            columns=columns, rows=rows, truncated=truncated, elapsed_ms=(time.perf_counter() - start) * 1000
        )

    def query_frame(self, sql: str, *, max_rows: int) -> pd.DataFrame:
        guarded = guard_sql(sql, dialect=self.dialect, allowed_tables=self.tables(), max_rows=max_rows)
        columns, raw = self._execute(guarded.sql, max_rows + 1)
        if len(raw) > max_rows:
            raise QueryError(
                f"input query returned more than {max_rows} rows; aggregate or filter in SQL before loading into Python"
            )
        return pd.DataFrame.from_records([tuple(json_safe(v) for v in r) for r in raw], columns=columns)

    def execute_trusted(self, sql: str) -> QueryResult:
        columns, raw = self._execute(sql, 10_000)
        return QueryResult(columns=columns, rows=[[json_safe(v) for v in r] for r in raw])
