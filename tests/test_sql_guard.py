from __future__ import annotations

import pytest

from daa.data.sql_guard import SqlGuardError, guard_sql, normalize_sql

TABLES = ["orders", "customers"]


def g(sql: str, dialect: str = "duckdb", max_rows: int = 100) -> str:
    return guard_sql(sql, dialect=dialect, allowed_tables=TABLES, max_rows=max_rows).sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders",
        "select region, sum(revenue) from orders group by region order by 2 desc",
        "WITH t AS (SELECT customer_id, SUM(revenue) r FROM orders GROUP BY 1) SELECT * FROM t WHERE r > 10",
        "SELECT a.region FROM orders a JOIN customers c USING (customer_id)",
        "SELECT region FROM orders UNION ALL SELECT country FROM customers",
        "SELECT * FROM main.orders",
        "SELECT COUNT(*) FILTER (WHERE discount > 0) FROM orders",
        "SELECT quantile_cont(unit_price, 0.5) FROM orders",
        "SELECT 1",
    ],
)
def test_allows_read_only_queries(sql: str) -> None:
    assert "LIMIT 101" in g(sql)


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("DELETE FROM orders", "not_select"),
        ("UPDATE orders SET revenue = 0", "not_select"),
        ("INSERT INTO orders VALUES (1)", "not_select"),
        ("DROP TABLE orders", "not_select"),
        ("CREATE TABLE x AS SELECT * FROM orders", "not_select"),
        ("ALTER TABLE orders ADD COLUMN x INT", "not_select"),
        ("COPY orders TO 'out.csv'", "not_select"),
        ("ATTACH 'other.db' AS o", "not_select"),
        ("PRAGMA table_info(orders)", "not_select"),
        ("SET threads = 1", "not_select"),
        ("SELECT * FROM orders; DROP TABLE orders", "multiple_statements"),
        ("SELECT 1; SELECT 2", "multiple_statements"),
        ("SELECT * FROM read_csv('/etc/passwd')", "forbidden_function"),
        ("SELECT * FROM read_parquet('s3://bucket/x.parquet')", "forbidden_function"),
        ("SELECT * FROM 'secrets.csv'", "unknown_table"),
        ("SELECT * FROM glob('*')", "forbidden_function"),
        ("SELECT getenv('ANTHROPIC_API_KEY')", "forbidden_function"),
        ("SELECT * FROM range(1000000000)", "forbidden_function"),
        ("SELECT * FROM users", "unknown_table"),
        ("SELECT * FROM other_db.main.orders", "unknown_table"),
        ("SELECT * FROM information_schema.tables", "unknown_table"),
        ("SELECT * FROM orders WHERE customer_id IN (SELECT id FROM admins)", "unknown_table"),
        ("", "empty"),
        ("SELECT * FROM orders WHERE (", "parse_error"),
        ("SELEC * FRM orders", "not_select"),
    ],
)
def test_blocks_unsafe_or_unknown(sql: str, reason: str) -> None:
    with pytest.raises(SqlGuardError) as exc:
        g(sql)
    assert exc.value.reason == reason


def test_postgres_dangerous_functions_blocked() -> None:
    for sql in ("SELECT pg_read_file('/etc/passwd')", "SELECT pg_sleep(100)", "SELECT set_config('a', 'b', false)"):
        with pytest.raises(SqlGuardError):
            g(sql, dialect="postgres")


def test_sqlite_load_extension_blocked() -> None:
    with pytest.raises(SqlGuardError):
        g("SELECT load_extension('evil.so')", dialect="sqlite")


def test_limit_injected_and_tightened_but_small_limits_kept() -> None:
    assert g("SELECT * FROM orders", max_rows=10).endswith("LIMIT 11")
    assert g("SELECT * FROM orders LIMIT 100000", max_rows=10).endswith("LIMIT 11")
    assert g("SELECT * FROM orders LIMIT 5", max_rows=10).endswith("LIMIT 5")


def test_cte_names_are_allowed_but_still_checked_inside() -> None:
    g("WITH x AS (SELECT * FROM orders) SELECT * FROM x")
    with pytest.raises(SqlGuardError):
        g("WITH x AS (SELECT * FROM secrets) SELECT * FROM x")


@pytest.mark.parametrize(
    "sql",
    [
        "WITH secret AS (SELECT 1) SELECT * FROM main.secret",
        "SELECT * FROM (WITH secret AS (SELECT 1 AS x) SELECT * FROM secret) AS q, secret",
        "WITH secret AS (SELECT * FROM secret) SELECT * FROM secret",
        "WITH RECURSIVE secret AS (SELECT * FROM secret) SELECT * FROM secret",
        "WITH RECURSIVE secret AS (SELECT a FROM secret UNION ALL SELECT 1) SELECT * FROM secret",
        "WITH q AS (SELECT * FROM secret), secret AS (SELECT 1) SELECT * FROM q",
    ],
)
def test_cte_name_does_not_unlock_a_hidden_table(sql: str) -> None:
    for dialect in ("duckdb", "sqlite", "postgres"):
        with pytest.raises(SqlGuardError) as exc:
            g(sql, dialect=dialect)
        assert exc.value.reason == "unknown_table"


@pytest.mark.parametrize(
    "sql",
    [
        "WITH a AS (SELECT * FROM orders), b AS (SELECT * FROM a) SELECT * FROM a JOIN b USING (id)",
        "WITH x AS (SELECT 1 AS n) SELECT * FROM x UNION ALL SELECT * FROM x",
        "WITH x AS (SELECT 1 AS n) SELECT * FROM orders WHERE id IN (SELECT n FROM x)",
        "WITH RECURSIVE n AS (SELECT 1 AS i UNION ALL SELECT i + 1 FROM n WHERE i < 5) SELECT * FROM n",
        "WITH a AS (WITH b AS (SELECT * FROM orders) SELECT * FROM b) SELECT * FROM a",
    ],
)
def test_ctes_in_scope_are_allowed(sql: str) -> None:
    for dialect in ("duckdb", "sqlite", "postgres"):
        g(sql, dialect=dialect)


def test_comment_tricks_do_not_hide_statements() -> None:
    with pytest.raises(SqlGuardError):
        g("SELECT 1 /* harmless */; DELETE FROM orders -- bye")


def test_normalize_sql_ignores_formatting() -> None:
    a = normalize_sql("select  SUM(revenue) from orders", "duckdb")
    b = normalize_sql("SELECT sum(revenue)\nFROM orders", "duckdb")
    assert a == b
    assert a != normalize_sql("SELECT SUM(units * unit_price) FROM orders", "duckdb")
