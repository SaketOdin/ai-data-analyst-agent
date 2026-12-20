"""Dataset catalog: maps dataset ids to their profile and a guarded data source.

File-backed datasets (uploaded CSVs in DuckDB, connected SQLite files) are persisted
to ``catalog.json`` so they survive restarts. Postgres connections are kept in
memory only, so DSNs (which contain credentials) are never written to disk.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from daa.data.duckdb_source import DuckDBSource
from daa.data.sqlite_source import SQLiteSource
from daa.domain import DatasetInfo
from daa.ports import DataSource


class InMemoryCatalog:
    def __init__(self) -> None:
        self._items: dict[str, tuple[DatasetInfo, DataSource]] = {}
        self._lock = threading.Lock()

    def register(self, info: DatasetInfo, source: DataSource) -> None:
        with self._lock:
            self._items[info.dataset_id] = (info, source)

    def get(self, dataset_id: str) -> tuple[DatasetInfo, DataSource] | None:
        return self._items.get(dataset_id)

    def list(self) -> list[DatasetInfo]:
        return sorted((i for i, _ in self._items.values()), key=lambda i: i.created_at, reverse=True)


class FileCatalog(InMemoryCatalog):
    def __init__(self, path: Path, timeout_s: float) -> None:
        super().__init__()
        self._path = path
        self._timeout_s = timeout_s
        self._load()

    def register(self, info: DatasetInfo, source: DataSource) -> None:
        super().register(info, source)
        self._save()

    def _save(self) -> None:
        entries = []
        for info, source in self._items.values():
            location = getattr(source, "db_path", None)
            if info.kind == "postgres" or location is None:
                continue
            entries.append({"info": info.model_dump(mode="json"), "path": str(location)})
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def _load(self) -> None:
        if not self._path.is_file():
            return
        for entry in json.loads(self._path.read_text(encoding="utf-8")):
            info = DatasetInfo.model_validate(entry["info"])
            path = Path(entry["path"])
            if not path.is_file():
                continue
            source: DataSource = (
                DuckDBSource(path, self._timeout_s) if info.kind == "duckdb" else SQLiteSource(path, self._timeout_s)
            )
            self._items[info.dataset_id] = (info, source)
