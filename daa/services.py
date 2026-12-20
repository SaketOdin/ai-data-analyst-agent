"""Application services: the use cases behind the API and CLI."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import structlog

from daa.agent.orchestrator import Orchestrator
from daa.config import Settings
from daa.data.duckdb_source import DuckDBSource, ingest_csvs
from daa.data.postgres_source import PostgresSource
from daa.data.profiling import profile_dataset
from daa.data.sqlite_source import SQLiteSource
from daa.domain import DatasetInfo, RunEvent, RunRecord, new_id
from daa.ports import DatasetCatalog, DataSource, RunStore

log = structlog.get_logger("daa.services")


class NotFoundError(LookupError):
    pass


class InvalidRequestError(ValueError):
    pass


class AnalystService:
    def __init__(
        self, *, settings: Settings, catalog: DatasetCatalog, runs: RunStore, orchestrator: Orchestrator
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.runs = runs
        self.orchestrator = orchestrator

    # ---------------------------------------------------------------- datasets
    def upload_csvs(self, name: str, files: dict[str, bytes]) -> DatasetInfo:
        if not files:
            raise InvalidRequestError("no files uploaded")
        limit = self.settings.max_upload_mb * 1024 * 1024
        total = sum(len(b) for b in files.values())
        if total > limit:
            raise InvalidRequestError(f"upload is {total / 1e6:.1f} MB; the limit is {self.settings.max_upload_mb} MB")
        for filename in files:
            if not filename.lower().endswith((".csv", ".tsv", ".txt")):
                raise InvalidRequestError(f"{filename}: only .csv/.tsv files are supported")

        dataset_id = new_id("ds")
        root = self.settings.data_dir / "datasets" / dataset_id
        raw_dir = root / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        try:
            for i, (filename, content) in enumerate(files.items()):
                # Never trust the client's filename as a path: store under an index.
                target = raw_dir / f"{i}.csv"
                target.write_bytes(content)
                paths[Path(filename).name] = target
            ingest_csvs(root / "data.duckdb", paths)
            source = DuckDBSource(root / "data.duckdb", self.settings.sql_timeout_s)
            info = DatasetInfo(dataset_id=dataset_id, name=name, kind="duckdb", tables=profile_dataset(source))
        except Exception as e:
            shutil.rmtree(root, ignore_errors=True)
            if isinstance(e, InvalidRequestError):
                raise
            raise InvalidRequestError(f"could not ingest CSV: {str(e).splitlines()[0]}") from e
        self.catalog.register(info, source)
        log.info("dataset_uploaded", dataset_id=dataset_id, tables=info.table_names())
        return info

    def connect_sqlite(self, name: str, path: str) -> DatasetInfo:
        resolved = Path(path).resolve()
        allowed = self.settings.allowed_db_paths()
        if not any(resolved.is_relative_to(d) for d in allowed):
            raise InvalidRequestError("path is outside DAA_ALLOWED_DB_DIRS")
        if not resolved.is_file():
            raise InvalidRequestError("SQLite file not found")
        source = SQLiteSource(resolved, self.settings.sql_timeout_s)
        return self._register(name, "sqlite", source)

    def connect_postgres(self, name: str, dsn: str) -> DatasetInfo:
        if not self.settings.postgres_enabled:
            raise InvalidRequestError("Postgres connections are disabled (set DAA_POSTGRES_ENABLED=true)")
        return self._register(name, "postgres", PostgresSource(dsn, self.settings.sql_timeout_s))

    def register_source(self, name: str, kind: str, source: DataSource) -> DatasetInfo:
        """Register an already-built source (used by the eval harness and tests)."""
        return self._register(name, kind, source)

    def _register(self, name: str, kind: str, source: DataSource) -> DatasetInfo:
        try:
            tables = profile_dataset(source)
        except Exception as e:
            raise InvalidRequestError(f"could not read database: {str(e).splitlines()[0]}") from e
        if not tables:
            raise InvalidRequestError("database has no tables")
        info = DatasetInfo(dataset_id=new_id("ds"), name=name, kind=kind, tables=tables)  # type: ignore[arg-type]
        self.catalog.register(info, source)
        return info

    def get_dataset(self, dataset_id: str) -> tuple[DatasetInfo, DataSource]:
        found = self.catalog.get(dataset_id)
        if found is None:
            raise NotFoundError(f"dataset {dataset_id} not found")
        return found

    # ---------------------------------------------------------------- questions
    def ask_stream(self, dataset_id: str, question: str) -> Iterator[RunEvent]:
        """Validates eagerly (so the API can return 4xx before streaming starts), then
        returns a lazy event stream. The run record is stored when the run ends."""
        question = question.strip()
        if not question:
            raise InvalidRequestError("question is empty")
        if len(question) > 2000:
            raise InvalidRequestError("question is too long (max 2000 characters)")
        info, source = self.get_dataset(dataset_id)
        return self._stream(info, source, question)

    def _stream(self, info: DatasetInfo, source: DataSource, question: str) -> Iterator[RunEvent]:
        for event in self.orchestrator.run(info, source, question):
            if event.type == "final":
                self.runs.save(RunRecord.model_validate(event.data))
            yield event

    def ask(self, dataset_id: str, question: str) -> RunRecord:
        final: RunRecord | None = None
        for event in self.ask_stream(dataset_id, question):
            if event.type == "final":
                final = RunRecord.model_validate(event.data)
        assert final is not None
        return final

    def get_run(self, run_id: str) -> RunRecord:
        run = self.runs.get(run_id)
        if run is None:
            raise NotFoundError(f"run {run_id} not found")
        return run
