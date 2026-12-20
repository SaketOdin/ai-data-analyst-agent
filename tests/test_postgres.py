"""Postgres connector against a real server. Skipped unless DAA_TEST_PG_DSN is set
(the CI `postgres` job provides one); never runs against a database you care about
- it creates and drops a table using a separate admin connection."""

from __future__ import annotations

import os

import pytest

from daa.data.sql_guard import SqlGuardError
from daa.ports import QueryError

DSN = os.environ.get("DAA_TEST_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set DAA_TEST_PG_DSN to run Postgres integration tests")


@pytest.fixture
def pg_source():  # type: ignore[no-untyped-def]
    psycopg = pytest.importorskip("psycopg")
    from daa.data.postgres_source import PostgresSource

    assert DSN is not None
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute("DROP TABLE IF EXISTS sales")
        admin.execute("CREATE TABLE sales (id int, region text, amount numeric(10,2))")
        admin.execute("INSERT INTO sales VALUES (1, 'West', 10.50), (2, 'East', 20.25), (3, 'West', 5.00)")
    yield PostgresSource(DSN, timeout_s=1.0)
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute("DROP TABLE IF EXISTS sales")


def test_guarded_queries(pg_source) -> None:  # type: ignore[no-untyped-def]
    assert "sales" in pg_source.tables()
    res = pg_source.query("SELECT region, SUM(amount) AS total FROM sales GROUP BY region ORDER BY region", max_rows=10)
    assert res.rows == [["East", 20.25], ["West", 15.5]]
    with pytest.raises(SqlGuardError):
        pg_source.query("DELETE FROM sales", max_rows=10)


def test_session_is_read_only_and_time_limited(pg_source) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(QueryError):
        pg_source.execute_trusted("DELETE FROM sales")
    with pytest.raises(QueryError, match="timeout"):
        pg_source.execute_trusted("SELECT pg_sleep(5)")
    assert pg_source.execute_trusted("SELECT COUNT(*) FROM sales").rows[0][0] == 3
