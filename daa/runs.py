"""Run store adapters: every question produces a stored, replayable run record
(plan, every LLM turn and tool call with inputs/outputs, verification, tokens, cost)."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from daa.domain import RunRecord


class InMemoryRunStore:
    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._lock = threading.Lock()

    def save(self, run: RunRecord) -> None:
        with self._lock:
            self._runs[run.run_id] = run.model_copy(deep=True)

    def get(self, run_id: str) -> RunRecord | None:
        run = self._runs.get(run_id)
        return run.model_copy(deep=True) if run else None

    def list(self, limit: int = 50) -> list[RunRecord]:
        return sorted(self._runs.values(), key=lambda r: r.started_at, reverse=True)[:limit]


class SqliteRunStore:
    """One JSON document per run plus a few indexed columns for listing/filtering."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = threading.Lock()
        with self._connect() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS runs ("
                " run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, status TEXT NOT NULL,"
                " started_at TEXT NOT NULL, cost_usd REAL NOT NULL, record TEXT NOT NULL)"
            )
            con.execute("CREATE INDEX IF NOT EXISTS runs_started ON runs(started_at)")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self._path, timeout=10)
        try:
            with con:  # commit / rollback
                yield con
        finally:
            con.close()

    def save(self, run: RunRecord) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                "INSERT INTO runs(run_id, dataset_id, status, started_at, cost_usd, record) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET status=excluded.status, cost_usd=excluded.cost_usd, "
                "record=excluded.record",
                (
                    run.run_id,
                    run.dataset_id,
                    run.status,
                    run.started_at.isoformat(),
                    run.cost_usd,
                    run.model_dump_json(),
                ),
            )

    def get(self, run_id: str) -> RunRecord | None:
        with self._connect() as con:
            row = con.execute("SELECT record FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return RunRecord.model_validate_json(row[0]) if row else None

    def list(self, limit: int = 50) -> list[RunRecord]:
        with self._connect() as con:
            rows = con.execute("SELECT record FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        return [RunRecord.model_validate_json(r[0]) for r in rows]
