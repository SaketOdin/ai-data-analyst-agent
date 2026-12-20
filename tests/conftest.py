from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from daa.config import Settings
from daa.data.duckdb_source import DuckDBSource, ingest_csvs
from daa.data.profiling import profile_dataset
from daa.data.sqlite_source import SQLiteSource
from daa.domain import DatasetInfo
from daa.sandbox.local import LocalSubprocessSandbox

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path, "charts_png": False, "_env_file": None}
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture(scope="session")
def sample_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sample") / "sample.duckdb"
    ingest_csvs(path, {"orders.csv": SAMPLE / "orders.csv", "customers.csv": SAMPLE / "customers.csv"})
    return path


@pytest.fixture
def duck(sample_db: Path) -> DuckDBSource:
    return DuckDBSource(sample_db, timeout_s=5.0)


@pytest.fixture
def duck_info(duck: DuckDBSource) -> DatasetInfo:
    return DatasetInfo(dataset_id="ds_test", name="sample", kind="duckdb", tables=profile_dataset(duck))


@pytest.fixture
def sqlite_db(tmp_path: Path) -> Path:
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL);
        INSERT INTO products (name, price) VALUES ('pen', 1.5), ('desk', 250.0), ('lamp', 40.0);
        """
    )
    con.commit()
    con.close()
    return path


@pytest.fixture
def sqlite_source(sqlite_db: Path) -> SQLiteSource:
    return SQLiteSource(sqlite_db, timeout_s=2.0)


@pytest.fixture(scope="session")
def sandbox() -> LocalSubprocessSandbox:
    return LocalSubprocessSandbox(
        allowed_imports=Settings(_env_file=None).allowed_imports(),  # type: ignore[call-arg]
        timeout_s=60.0,
    )
