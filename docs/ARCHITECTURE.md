# Architecture

## 1. What the system does

A user uploads CSVs (or registers a SQLite / Postgres database) and asks a question in
plain English. An agent built on Claude plans the analysis, runs read-only SQL, runs
Python for statistics in a sandbox, draws charts, and submits an answer. A
deterministic verifier then checks the numbers before the answer is accepted: if a
figure cannot be traced to a tool result or an independent re-derivation disagrees,
the agent is sent back to re-analyze (bounded). Every step is streamed to the client
over SSE and stored as a run record.

## 2. Component view

```mermaid
flowchart TB
    subgraph Clients
        UI[Web UI / curl / CLI]
    end
    subgraph API["FastAPI (daa.api)"]
        UP[POST /datasets/upload]
        CO[POST /datasets/connect]
        ASK["POST /datasets/{id}/ask (SSE)"]
        RUN["GET /runs/{id}"]
    end
    subgraph Core["Agent core (daa.agent)"]
        ORCH[Orchestrator<br/>bounded tool-use loop]
        TOOLS[ToolExecutor<br/>schema-validated tools]
        VER[Verifier<br/>traceability + independent re-derivation]
    end
    subgraph Ports["Ports (daa.ports)"]
        LLMP[[LLM]]
        DSP[[DataSource]]
        SBP[[Sandbox]]
        RSP[[RunStore]]
    end
    subgraph Adapters
        CL[ClaudeLLM<br/>beta Messages API]
        FK[ScriptedLLM / DemoLLM]
        DUCK[DuckDB<br/>read-only, no external access]
        SQLI[SQLite<br/>mode=ro + query_only]
        PG[Postgres<br/>read-only txn]
        LOC[Local subprocess sandbox]
        HOST[Anthropic code execution]
        STORE[SQLite run store]
    end
    GUARD{{SQL guard<br/>sqlglot allowlist}}

    UI --> API
    UP --> DUCK
    CO --> SQLI & PG
    ASK --> ORCH
    RUN --> RSP
    ORCH --> LLMP
    ORCH --> TOOLS
    ORCH --> VER
    ORCH --> RSP
    TOOLS --> DSP
    TOOLS --> SBP
    VER --> DSP
    LLMP -.-> CL & FK
    DSP -.-> GUARD
    GUARD -.-> DUCK & SQLI & PG
    SBP -.-> LOC & HOST
    RSP -.-> STORE
```

Hexagonal layout: the agent core depends only on the protocols in `daa/ports.py`.
`daa/container.py` is the single composition root that picks adapters from settings
(`DAA_LLM_PROVIDER`, `DAA_SANDBOX_BACKEND`, ...). Tests and the eval inject fakes
through the same constructor, so the full loop runs offline with no network.

| Package | Responsibility |
|---|---|
| `daa/agent/orchestrator.py` | Manual tool-use loop, budgets, events, re-analysis |
| `daa/agent/tools.py` | Tool JSON schemas (`strict: true`), input validation, tool execution |
| `daa/agent/verifier.py` | Interpret-and-check step: number traceability and independent SQL checks |
| `daa/data/sql_guard.py` | Parse-time SQL allowlist, table allowlist, LIMIT injection |
| `daa/data/*_source.py` | DuckDB / SQLite / Postgres adapters with read-only connections and timeouts |
| `daa/data/profiling.py` | Schema + column profile given to the model |
| `daa/sandbox/` | Static policy, subprocess sandbox, hosted code-execution adapter |
| `daa/llm/` | Claude adapter and offline fakes |
| `daa/runs.py` | Run store adapters |

## 3. One question, end to end

```mermaid
sequenceDiagram
    participant C as Client
    participant O as Orchestrator
    participant M as Claude
    participant T as Tools
    participant G as SQL guard + DuckDB
    participant S as Sandbox
    participant V as Verifier
    C->>O: ask(question)  [SSE opens]
    O->>M: system + tools (cached) + profile + question
    M-->>O: write_plan, query_database
    O->>T: validate inputs (jsonschema)
    T->>G: guard -> read-only execute (timeout, row cap)
    G-->>T: rows
    O-->>C: plan, tool_call, tool_result events
    O->>M: assistant content (verbatim) + tool_results (one message)
    M-->>O: run_python(inputs: [SQL]) , make_chart
    T->>G: input queries (guarded, row-capped)
    T->>S: code + DataFrames
    S-->>T: JSON result
    O->>M: tool_results
    M-->>O: submit_answer(answer, key_figures[source_call_id, check_sql])
    O->>V: verify
    V->>G: run check_sql (guarded)
    alt verification failed and budget left
        O->>M: tool_result(is_error) with the issues
        M-->>O: more tools ... submit_answer
    else passed / warnings / out of re-analysis budget
        O-->>C: verification, final (run record)
    end
```

## 4. Safety layers

**SQL** (three independent layers, any one of which blocks writes):

1. `sql_guard.guard_sql`: sqlglot parse in the source's dialect; exactly one statement;
   root must be a query; no DDL/DML/command nodes anywhere in the tree; every table
   must be a known table or a CTE; file-reading and side-effect functions are blocked
   (`read_csv`, `glob`, `getenv`, `pg_read_file`, `pg_sleep`, `load_extension`, ...);
   `LIMIT max_rows+1` injected or tightened. Parse failure means rejection.
2. Read-only connections: DuckDB `read_only=True` with `enable_external_access=false`
   and `lock_configuration=true`; SQLite `mode=ro` URI plus `PRAGMA query_only`;
   Postgres `default_transaction_read_only=on` and a read-only session.
3. Runtime limits: statement timeout (DuckDB `interrupt()` from a timer, SQLite
   progress handler, Postgres `statement_timeout`) and a `fetchmany` row cap.

Python inputs come only from guarded SQL; the sandbox never gets a database handle.

**Python sandbox** (local adapter): AST policy check (import allowlist, no
`open`/`eval`/`exec`/dunder access/file I/O attributes) -> fresh temp dir -> `python -I`
with a scrubbed environment (no API keys) -> wall-clock timeout -> on POSIX
`RLIMIT_AS`/`RLIMIT_CPU`/`RLIMIT_FSIZE`/`RLIMIT_NOFILE` -> in-process network block
and import guard for user code -> JSON-only results. **This is defence in depth, not a
hard boundary**; production should put the sandbox in a gVisor/Firecracker container
with no network, or use the hosted adapter (ADR 0002).

**Prompt injection**: dataset values reach the model in the profile and in tool
results. The system prompt marks them as untrusted data; the profile is XML-escaped;
and the damage an injected instruction can do is limited by construction: the tools
are read-only, the sandbox has no network or secrets, and answers are verified
against the data.

## 5. Claude API usage

* `client.beta.messages.create`, model `claude-opus-5-5`, `thinking={"type": "adaptive"}`,
  `output_config={"effort": DAA_CLAUDE_EFFORT}` (default `medium`).
* `betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"`: if a safety
  classifier declines, the API retries on its default fallback model in the same call.
  Cost is computed from `response.model`, so a fallback run is priced correctly.
* `stop_reason` is checked before content is used: `refusal` ends the run as
  `refused` (with `stop_details.category`), `max_tokens` with a partial tool call
  returns error tool results instead of executing it, `pause_turn` is resumed.
* No `budget_tokens`, no `temperature`/`top_p`/`top_k`, no assistant prefill, no forced
  `tool_choice` (`auto` + `strict: true` tools + a prompt that names `submit_answer`).
* Prompt caching: breakpoints on the static system prompt and the last tool, plus
  top-level automatic caching for the growing conversation inside a run. The system
  prompt contains no dataset or timestamp, so it is shared across every question.
* Assistant content blocks (including thinking blocks) are appended back unchanged;
  all tool results of a turn go back in one user message.
* Calls are non-streaming (the loop needs complete turns to validate and trace), so
  `eager_input_streaming` is not used; tool inputs are validated with `jsonschema`
  anyway before execution. The SSE stream to the client is per *step*, not per token.

## 6. Budgets, accounting and tracing

Per question: `agent_max_steps` LLM turns, `agent_max_tool_calls`, `agent_max_reanalysis`
verifier send-backs, and `agent_max_cost_usd`. Hitting one ends the run with status
`budget_exhausted` (a nudge to submit is injected one step before the step limit).

Token usage (input, output, cache read, cache write) is summed per turn, including
tokens spent by the hosted sandbox, and priced with `daa/pricing.py`. The run record
holds the plan, every LLM turn (stop reason, text, tool calls, usage, latency), every
tool call (input, full output, error flag, latency), every verification check, charts,
totals and the final answer. Structured logs (structlog, JSON in prod) carry `run_id`;
Prometheus exposes runs by status, cost and latency histograms, tool calls by outcome,
SQL guard rejections by reason, verification outcomes and LLM tokens.

## 7. Scaling and what would change in production

* **State**: datasets are DuckDB files and runs live in SQLite on local disk, so one
  replica (StatefulSet + PVC). To scale out: run store -> Postgres, datasets -> object
  storage (DuckDB reads Parquet from S3) with a per-dataset cache on each replica.
* **Long runs**: a run takes several model turns. SSE keeps the HTTP request open; at
  scale, move runs to a queue + worker and let clients subscribe to run events.
* **Sandbox**: separate sandbox service on gVisor nodes, or the hosted adapter.
* **Auth/tenancy**: API keys today; production needs per-tenant dataset isolation and
  per-tenant budgets (the cost accounting is already per run).
