# ADR 0004: A parsed SQL allowlist plus read-only connections

**Status:** accepted

## Context

The model writes SQL. Even with read-only intent, a prompt-injected or confused model
could try DDL/DML, multiple statements, file reads (`read_csv('/etc/passwd')`),
environment reads (`getenv`), or very expensive queries.

Regex filters are easy to bypass (comments, casing, string tricks). A read-only
connection alone does not stop file reads or resource exhaustion.

## Decision

Three layers, each sufficient to block writes on its own:

1. **Parse, then allowlist** (`daa/data/sql_guard.py`, sqlglot in the source dialect):
   exactly one statement; the root must be a query; reject any DDL/DML/command node
   anywhere in the tree; every table must be a known table or a CTE of the same
   statement (no other schemas or catalogs); reject table-valued functions and a
   blocklist of file / side-effect functions; inject or tighten `LIMIT`.
   If parsing fails the statement is rejected.
2. **Read-only connections** with external access disabled (DuckDB) or `query_only`
   (SQLite) or a read-only transaction (Postgres).
3. **Runtime limits**: statement timeout and row cap.

The verifier's `check_sql` and every `run_python` input go through the same guard.

## Consequences

* The guard is unit-tested against a catalogue of attacks; rejections are returned to
  the model as tool errors with a reason code, and counted in
  `daa_sql_blocked_total{reason}`.
* The table allowlist also blocks `information_schema` probing; the model gets the
  schema from the profile instead.
* A function blocklist can miss new functions in a future engine version. Layer 2
  (external access off, read-only) is what makes that survivable.
* Some legitimate SQL is rejected (e.g. table functions like `range()`); the model is
  told why and can rephrase.
