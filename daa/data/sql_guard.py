"""SQL guard: parse model-written SQL and allow only single, read-only queries.

This is the *first* of three layers (see docs/adr/0004-sql-guard.md):

1. **Parse-time allowlist (this module).** The statement is parsed with sqlglot in the
   source's dialect. Exactly one statement is allowed; its root must be a query
   (``SELECT`` / ``WITH ... SELECT`` / set operations). Any DDL/DML/command node
   anywhere in the tree is rejected, every table reference must be a known table (or
   a CTE defined in the same statement), and table-valued / file-reading functions
   (``read_csv``, ``glob``, ``pg_read_file`` ...) are blocked. A row ``LIMIT`` is
   injected or tightened.
2. **Read-only connection.** DuckDB ``read_only=True`` + ``enable_external_access=false``,
   SQLite ``mode=ro`` + ``PRAGMA query_only``, Postgres read-only transaction.
3. **Runtime limits.** Statement timeout and a ``fetchmany`` row cap.

A parse failure is a rejection: we never fall back to "run it anyway".
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

# Statement / clause node types that must never appear anywhere in the tree.
_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, name, None)
        for name in (
            "Insert",
            "Update",
            "Delete",
            "Merge",
            "Create",
            "Drop",
            "Alter",
            "TruncateTable",
            "Command",
            "Copy",
            "Pragma",
            "Set",
            "Attach",
            "Detach",
            "Use",
            "Grant",
            "Revoke",
            "Transaction",
            "Commit",
            "Rollback",
            "Into",
            "LoadData",
            "Kill",
            "Analyze",
            "Install",
            "Describe",
            "Show",
            "Cache",
            "Uncache",
            "Refresh",
        )
    )
    if isinstance(t, type)
)

# Functions that read files / remote data or have side effects. Matched case-insensitively
# on the function name, wherever it appears (FROM clause or expression).
BLOCKED_FUNCTIONS = frozenset(
    {
        # DuckDB file / remote readers and introspection of the host
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "parquet_scan",
        "read_json",
        "read_json_auto",
        "read_json_objects",
        "read_ndjson",
        "read_ndjson_auto",
        "read_text",
        "read_blob",
        "glob",
        "sqlite_scan",
        "sqlite_attach",
        "postgres_scan",
        "postgres_attach",
        "mysql_scan",
        "iceberg_scan",
        "delta_scan",
        "read_xlsx",
        "st_read",
        "duckdb_secrets",
        "getenv",
        "duckdb_settings",
        "duckdb_extensions",
        "query",
        "query_table",
        # SQLite
        "load_extension",
        "readfile",
        "writefile",
        "edit",
        "fts3_tokenizer",
        # Postgres
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "lo_import",
        "lo_export",
        "dblink",
        "dblink_exec",
        "pg_sleep",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "set_config",
        "current_setting",
        "pg_reload_conf",
        "copy",
    }
)


class SqlGuardError(ValueError):
    """Raised when a statement is not allowed. ``reason`` is a short machine code."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class GuardedQuery:
    sql: str  # rewritten SQL (with LIMIT) to execute
    tables: frozenset[str]
    limit: int


def _function_name(node: Any) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    if isinstance(node, exp.Func):
        return node.sql_name().lower()
    return ""


def guard_sql(
    sql: str,
    *,
    dialect: str,
    allowed_tables: Iterable[str],
    max_rows: int,
) -> GuardedQuery:
    """Validate ``sql`` and return a rewritten, row-limited statement.

    Raises :class:`SqlGuardError` if the statement is not a single read-only query
    over known tables.
    """
    if not sql or not sql.strip():
        raise SqlGuardError("empty", "SQL is empty")
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except ParseError as e:
        raise SqlGuardError("parse_error", f"could not parse SQL: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise SqlGuardError("multiple_statements", f"exactly one statement is allowed, got {len(statements)}")
    tree = statements[0]

    if not isinstance(tree, exp.Query):
        raise SqlGuardError("not_select", f"only SELECT/WITH queries are allowed, got {tree.key.upper()}")

    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise SqlGuardError("forbidden_statement", f"{node.key.upper()} is not allowed")
        name = _function_name(node)
        if name and name in BLOCKED_FUNCTIONS:
            raise SqlGuardError("forbidden_function", f"function {name}() is not allowed")
        if isinstance(node, exp.Lock):
            raise SqlGuardError("forbidden_statement", "locking clauses are not allowed")

    known = {t.lower() for t in allowed_tables}
    referenced: set[str] = set()
    for table in tree.find_all(exp.Table):
        # A table-valued function in FROM parses as Table(this=Anonymous/Func(...)).
        if not isinstance(table.this, exp.Identifier):
            fn = _function_name(table.this)
            raise SqlGuardError("forbidden_function", f"table function {fn or table.sql()}() is not allowed")
        if table.args.get("catalog") is not None:
            raise SqlGuardError("unknown_table", f"cross-database reference {table.sql()} is not allowed")
        name = table.name.lower()
        schema = table.db.lower() if table.db else ""
        if not schema and _is_cte(table):
            continue
        if schema and schema not in {"main", "public"}:
            raise SqlGuardError("unknown_table", f"schema {table.db!r} is not allowed")
        if name not in known:
            raise SqlGuardError("unknown_table", f"unknown table {table.name!r}; known tables: {sorted(known)}")
        referenced.add(name)

    limited = _apply_limit(tree, max_rows)
    return GuardedQuery(sql=limited.sql(dialect=dialect), tables=frozenset(referenced), limit=max_rows)


def _is_cte(table: exp.Table) -> bool:
    """True when an unqualified name resolves to a CTE that is in scope at this point.

    A CTE is visible in the query it is attached to and in later CTEs of the same WITH. Its own body
    sees it only in the recursive (right-hand) branch of a UNION under WITH RECURSIVE; anywhere
    else the same name is the real table, so it has to pass the allowlist.
    """
    name = table.name.lower()
    path: list[Any] = [table]
    while path[-1].parent is not None:
        path.append(path[-1].parent)
    inside = {id(node) for node in path}
    for node in path:
        with_ = node.args.get("with_") or node.args.get("with")  # the key was renamed in newer sqlglot
        if not isinstance(with_, exp.With):
            continue
        for cte in with_.expressions:
            within = id(cte) in inside
            if cte.alias_or_name.lower() == name:
                if not within:
                    return True
                body = cte.this
                return bool(
                    with_.args.get("recursive") and isinstance(body, exp.SetOperation) and id(body.expression) in inside
                )
            if within:
                break  # later CTEs are not visible from here
    return False


def _apply_limit(tree: exp.Query, max_rows: int) -> exp.Query:
    """Inject ``LIMIT max_rows + 1`` (the +1 lets the executor detect truncation), or
    tighten an existing literal limit that is larger than that."""
    cap = max_rows + 1
    existing = tree.args.get("limit")
    if isinstance(existing, exp.Limit):
        value = existing.expression
        if isinstance(value, exp.Literal) and value.is_int and int(value.this) <= cap:
            return tree
    return tree.limit(cap)


def normalize_sql(sql: str, dialect: str) -> str:
    """Canonical form used to tell whether a verification query is really independent."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except ParseError:
        return " ".join(sql.lower().split())
    return tree.sql(dialect=dialect, normalize=True, pretty=False).lower()
