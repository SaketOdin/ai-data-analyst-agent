# ADR 0003: DuckDB as the engine for uploaded CSVs

**Status:** accepted

## Context

Uploaded CSVs need a SQL engine. Options: SQLite, DuckDB, pandas only, or a shared
Postgres.

## Decision

Ingest each upload into its own DuckDB file (`read_csv` with `sample_size=-1`, so type
inference sees the whole file), then query it through read-only connections.

## Consequences

* Columnar, vectorised execution: analytical queries over millions of rows are fast
  without an index-tuning step. Rich analytical SQL (`quantile_cont`, `REGR_SLOPE`,
  `CORR`, `FILTER`, window functions) helps both the agent and the verifier.
* Good schema inference (dates, integers, doubles) gives the model accurate types.
* Per-dataset files isolate datasets and make deletion trivial.
* DuckDB can read files and URLs, so connections are opened with
  `enable_external_access=false` and `lock_configuration=true`, in addition to the
  guard's function blocklist.
* DuckDB allows one writer per file; ingestion is the only write and completes before
  the dataset is registered. Horizontal scaling needs shared storage (Parquet on object
  storage), see ARCHITECTURE "Scaling".
* SQLite remains supported for connecting existing databases; Postgres is optional.
