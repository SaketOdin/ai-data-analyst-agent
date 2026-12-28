# AI Data Analyst Agent

Upload a CSV or connect a database, ask a question in plain English, and get back the
**SQL** it ran, the **Python analysis**, **charts**, and a written answer in which
**every key number is verified** against the data before you see it.

Built to demonstrate AI engineering and system design: a Claude agent with tool
calling, sandboxed code execution, a deterministic verification step, layered SQL
safety, per-question budgets and cost accounting, full run tracing, and an offline
eval with independently computed ground truth.

![CI](https://github.com/SaketOdin/ai-data-analyst-agent/actions/workflows/ci.yml/badge.svg)

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [Highlights](#highlights)
- [Architecture](#architecture)
- [High-level design](#high-level-design)
- [Low-level design](#low-level-design)
- [Design decisions](#design-decisions)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Security model (read this before deploying)](#security-model-read-this-before-deploying)
- [Project layout](#project-layout)
- [Status and limitations](#status-and-limitations)
- [Run in a dev container](#run-in-a-dev-container)
- [Glossary](#glossary)
- [License](#license)

## The problem

Asking an AI about your data sounds ideal, until the number is wrong. Language models write convincing SQL that joins the wrong way, or report a figure that no query returned. A wrong number in a clear sentence is more dangerous than an error message.

There is a second risk. An agent that writes SQL and Python is running code nobody has read, next to your data.

## The solution

Let the model do the analysis, and let **plain code check it** before anyone sees the answer.

- Claude explores the tables, writes SQL, runs Python and draws charts.
- It must submit each key number together with the step it came from **and a second, different query** that should give the same value.
- A checker with no AI in it confirms both. If one fails, the agent is told what is wrong and tries again, at most twice.
- All SQL is read-only and goes through a parser. Python runs in a separate, limited process.
- You get the answer, the queries, the code, the charts and the result of the check.

## Highlights

| Area | What's implemented |
|---|---|
| **Agent** | Hand-written tool-use loop over Claude (`claude-opus-5-5`, adaptive thinking, `effort` configurable), assistant content (incl. thinking blocks) passed back verbatim, parallel tool results batched, `refusal` / `max_tokens` / `pause_turn` handled, server-side refusal fallback |
| **Verification** | Key figures must cite a tool call and pass an independent SQL re-derivation; untraceable numbers in the prose are flagged; bounded re-analysis loop |
| **SQL safety** | sqlglot-parsed allowlist (single SELECT/WITH, known tables only, no DDL/DML/commands, file and side-effect functions blocked), LIMIT injection, read-only connections (DuckDB with external access off, SQLite `mode=ro`, Postgres read-only txn), statement timeouts, row caps |
| **Python sandbox** | `Sandbox` port: local subprocess (AST policy, import allowlist, scrubbed env, timeout, POSIX rlimits, network block) or Anthropic server-side code execution |
| **Data** | CSV upload into DuckDB with schema inference and a column profile for the model; SQLite connect (restricted to allowed dirs); optional Postgres |
| **Budgets & cost** | Per-question limits on LLM turns, tool calls, dollars and re-analysis rounds; token and cost accounting per run (cache reads/writes included) |
| **Tracing** | Run record with plan, every LLM turn and tool call (inputs, outputs, latency, tokens), verification checks, charts; structlog; Prometheus metrics; optional OpenTelemetry |
| **Evaluation** | 22 questions over a bundled synthetic dataset, ground truth computed in pandas; offline in CI with a scripted fake LLM, `--live` against Claude |
| **Delivery** | FastAPI (upload, connect, ask with SSE, runs), CLI, minimal web UI, multi-stage non-root Docker image, Kubernetes manifests, GitHub Actions CI |

## Architecture

```mermaid
flowchart TD
    Q[User question] --> O
    subgraph O[Agent orchestrator: plans, bounded loop]
        direction LR
        P[write_plan]
        SQL[query_database<br/>read-only SQL]
        PY[run_python<br/>stats / models in a sandbox]
        CH[make_chart<br/>Vega-Lite + PNG]
    end
    O --> SUB[submit_answer<br/>answer + key figures + check SQL]
    SUB --> V{Interpret & verify<br/>traceable? independent<br/>query agrees?}
    V -- "issues (re-analyze, max N)" --> O
    V -- passed --> A[Answer + charts + full trace]
```

1. The **orchestrator** sends Claude the dataset profile (schema, types, ranges,
   category values) and the question; Claude writes a short plan.
2. It calls tools: **`query_database`** (guarded, read-only SQL), **`run_python`**
   (pandas / numpy / scipy in a sandbox; data comes in only through guarded SQL
   inputs) and **`make_chart`** (Vega-Lite spec plus PNG).
3. It finishes with **`submit_answer`**: the answer, its key figures, the tool call
   each figure came from, and an *independent* SQL query that re-derives it.
4. The **verifier** (plain code, not an LLM) checks each figure appears in its cited
   tool output, rejects a check query that merely repeats the original, re-runs the
   check query and compares, and flags any number in the prose it cannot trace.
   Failures go back to the agent to re-analyze, a bounded number of times.
5. The client sees every step live (SSE) and can fetch the stored run record later.

## High-level design

### Main parts

| Part | What it is responsible for | Code |
|---|---|---|
| **User** | Uploads data and asks in plain English. |  |
| **API or CLI** | Receives files and questions. | [`build_router`](daa/api.py) |
| **Analyst service** | Registers data and starts runs. | [`AnalystService`](daa/services.py) |
| **Orchestrator** | Lets Claude work step by step within limits. | [`Orchestrator`](daa/agent/orchestrator.py) |
| **Claude** | Writes the plan, queries, code and answer. | [`ClaudeLLM`](daa/llm/claude.py) |
| **Verifier** | Re-checks every important number. | [`Verifier`](daa/agent/verifier.py) |
| **SQL guard** | Refuses anything but one safe query. | [`guard_sql`](daa/data/sql_guard.py) |
| **Python sandbox** | Runs the model's Python away from the app. | [`LocalSubprocessSandbox`](daa/sandbox/local.py) |
| **Charts** | Turns query rows into a chart. | [`build_vega_lite`](daa/charts.py) |

### Layers

| Layer | Purpose | Where |
|---|---|---|
| Entry points | Web service and command line | [`api.py`](daa/api.py) [`main.py`](daa/main.py) [`cli.py`](daa/cli.py) [`static`](daa/static) |
| Use cases | Upload, connect and ask | [`daa/services.py`](daa/services.py) |
| Agent | The loop, tools, prompts and checker | [`daa/agent`](daa/agent) |
| Data access | Guarded queries for each database type | [`daa/data`](daa/data) |
| Running Python safely | Checks, limits and the separate process | [`daa/sandbox`](daa/sandbox) |
| Model and charts | Claude, offline stand-ins and drawing | [`daa/llm`](daa/llm), [`daa/charts.py`](daa/charts.py) |
| Shared basics | Data shapes, settings, runs and cost | [`domain.py`](daa/domain.py) [`ports.py`](daa/ports.py) [`config.py`](daa/config.py) [`container.py`](daa/container.py) [`runs.py`](daa/runs.py) [`pricing.py`](daa/pricing.py) [`observability.py`](daa/observability.py) |
| Evaluation and samples | Test questions and example data | [`evals`](evals), [`scripts`](scripts) |

### Tech stack

| Technology | Used for |
|---|---|
| Python + FastAPI | The web service and command line |
| Claude | Plans the analysis and writes the queries and code |
| DuckDB | Fast queries on uploaded files |
| SQLite and Postgres | Databases a user can connect |
| sqlglot | Reads and checks SQL before it runs |
| pandas, NumPy, SciPy | Analysis inside the sandbox |
| Vega-Lite, matplotlib | Charts |

## Low-level design

### Step by step: one question

1. ask_stream() loads the data set and starts a run. [`AnalystService.ask_stream`](daa/services.py)
2. Claude receives the table names, column types and sample values with the question. [`first_user_message`](daa/agent/prompts.py)
3. run() repeats: ask Claude, run the tool, send back the result. [`Orchestrator.run`](daa/agent/orchestrator.py)
4. Every tool request is checked against its expected shape. [`validate_input`](daa/agent/tools.py)
5. SQL is read, and refused unless it is a single safe query. [`guard_sql`](daa/data/sql_guard.py)
6. Python runs in a separate process with a time limit and no network. [`LocalSubprocessSandbox.run`](daa/sandbox/local.py)
7. Claude submits an answer with key numbers and a second query for each. [`_parse_answer`](daa/agent/orchestrator.py)
8. The verifier looks for each number in the tool output, then runs the second query. [`Verifier.verify`](daa/agent/verifier.py)
9. If something is wrong, Claude is told what, and tries again. [`verification_feedback`](daa/agent/prompts.py)
10. The finished run is saved with every step and its cost. [`SqliteRunStore.save`](daa/runs.py)

### One question

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant M as Claude
    participant T as SQL / Python / charts
    participant V as Verifier (plain code)
    U->>O: question
    loop within the limits
        O->>M: question + results so far
        M->>T: tool call
        T-->>O: result
    end
    M->>O: answer + key numbers + check queries
    O->>V: verify
    alt a number fails
        V-->>M: what is wrong
    else all good
        O-->>U: answer, evidence, check result
    end
```

### What the verifier looks for

| Code | Level | Meaning |
|---|---|---|
| `unknown_source` | error | The number names a step that does not exist or failed |
| `value_not_in_source` | error | The step's output does not contain this number |
| `check_not_independent` | error | The second query is the same as the first |
| `check_failed` | error | The second query does not run |
| `no_independent_check` | warning | No second query was given |
| `no_key_figures` | warning | Nothing to verify |

The result of the second query is also compared with the claimed value, with a tolerance of 0.5%.

### SQL safety, in layers

1. **Parser:** one statement, `SELECT` or `WITH` only; no changes, locks, table functions, other databases or dangerous functions; only known tables.
2. **Limit:** the query is rewritten to return at most 200 rows.
3. **Connection:** read-only.
4. **Time:** 10 seconds.

### Python sandbox

Code is checked against a list of allowed imports, then runs in a separate process with its own temporary folder, a 20-second limit, a memory limit and no network access. `anthropic_exec.py` is an alternative that runs the code in Anthropic's hosted sandbox.

### Limits for each question

12 steps · 24 tool calls · 2 re-analysis rounds · $1.00.

### Stored run (`RunRecord`)

Question, plan, every step with input and output, answer, verification report, charts, tokens, cost, and how often the agent had to try again.

## Design decisions

* **Own agent loop instead of a framework** - per-step tracing, budgets, input
  validation and verifier feedback are the core of the product, and the loop is ~150
  lines. ([ADR 0001](docs/adr/0001-own-agent-loop.md))
* **Sandbox behind a port** - local subprocess by default, Anthropic server-side code
  execution as an option, same tool contract. ([ADR 0002](docs/adr/0002-sandbox-port.md))
* **DuckDB for uploads** - fast analytical SQL, whole-file type inference, rich
  functions the verifier can use. ([ADR 0003](docs/adr/0003-duckdb-for-uploads.md))
* **Parsed SQL allowlist + read-only connections** - regex filters are bypassable,
  read-only alone doesn't stop file reads. ([ADR 0004](docs/adr/0004-sql-guard.md))
* **Deterministic verification** - cheap, testable checks catch invented or mis-copied
  numbers without a second LLM. ([ADR 0005](docs/adr/0005-deterministic-verification.md))
* **Python gets data only through guarded SQL** - one choke point for data access; the
  sandbox never holds a connection or credentials.
* **Hexagonal architecture** - ports in `daa/ports.py`, adapters per concern, one
  composition root in `daa/container.py`; the whole loop runs offline in tests.

Full design, sequence diagram, Claude API conventions and scaling notes:
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**. How to talk about it:
**[docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)**.

## Quick start

### Offline (no API key)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                         # unit, integration and API tests
python -m evals.run_eval          # offline eval (scripted fake LLM)

daa sample                        # ingest the bundled sample dataset, prints a dataset id
daa ask <dataset_id> "How many orders are there?"   # offline demo model
```

The default `DAA_LLM_PROVIDER=fake` is a deterministic demo model (it counts rows) so
the whole stack runs without credentials. Real analysis needs Claude:

### With Claude

```bash
ant auth login                    # or set ANTHROPIC_API_KEY
export DAA_LLM_PROVIDER=claude
daa ask <dataset_id> "Which region grew fastest from Q3 to Q4, and is the trend significant?"
daa run <run_id>                  # the full stored trace as JSON
```

### HTTP API

```bash
uvicorn --factory daa.main:create_app --reload     # http://localhost:8000 (UI) and /docs

curl -F "files=@data/sample/orders.csv" -F "files=@data/sample/customers.csv" \
     -F name=sales http://localhost:8000/v1/datasets/upload
curl -N -X POST http://localhost:8000/v1/datasets/<dataset_id>/ask \
     -H 'Content-Type: application/json' -d '{"question": "Top 3 categories by revenue?"}'
curl http://localhost:8000/v1/runs/<run_id>
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/datasets/upload` | Multipart CSV upload -> DuckDB dataset with profile |
| `POST /v1/datasets/connect` | Register a SQLite file (inside `DAA_ALLOWED_DB_DIRS`) or Postgres DSN (if enabled) |
| `GET /v1/datasets[/{id}]` | List / inspect datasets and their profiles |
| `POST /v1/datasets/{id}/ask` | Ask; SSE stream of `run_started`, `plan`, `llm_turn`, `tool_call`, `tool_result`, `verification`, `final` (or `"stream": false` for JSON) |
| `GET /v1/runs[/{id}]` | Stored run records; `GET /v1/runs/{id}/charts/{chart_id}.png` |
| `/healthz`, `/readyz`, `/metrics` | Probes and Prometheus |

Configuration is environment-driven (`DAA_` prefix); see [.env.example](.env.example).

## Configuration

Settings are read from environment variables or a `.env` file (start from [`.env.example`](.env.example)).

<details>
<summary>All 28 settings with their defaults</summary>

From [`daa/config.py`](daa/config.py):

| Environment variable | Default | Notes |
|---|---|---|
| `DAA_ENV` | `dev` |  |
| `DAA_SERVICE_NAME` | `ai-data-analyst-agent` |  |
| `DAA_DATA_DIR` | `var` |  |
| `DAA_LLM_PROVIDER` | `fake` |  |
| `DAA_CLAUDE_MODEL` | `claude-opus-5-5` |  |
| `DAA_CLAUDE_EFFORT` | `medium` |  |
| `DAA_CLAUDE_MAX_TOKENS` | `16000` |  |
| `DAA_AGENT_MAX_STEPS` | `12` | LLM turns |
| `DAA_AGENT_MAX_TOOL_CALLS` | `24` |  |
| `DAA_AGENT_MAX_REANALYSIS` | `2` | times the verifier may send the agent back |
| `DAA_AGENT_MAX_COST_USD` | `1.0` |  |
| `DAA_SQL_MAX_ROWS` | `200` | rows returned to the model per query |
| `DAA_SQL_TIMEOUT_S` | `10.0` |  |
| `DAA_SANDBOX_MAX_INPUT_ROWS` | `200000` | rows a run_python input may load |
| `DAA_SANDBOX_BACKEND` | `local` |  |
| `DAA_SANDBOX_TIMEOUT_S` | `20.0` |  |
| `DAA_SANDBOX_MEMORY_MB` | `2048` | RLIMIT_AS (virtual memory) on POSIX only |
| `DAA_SANDBOX_ALLOWED_IMPORTS` | `DEFAULT_ALLOWED_IMPORTS` |  |
| `DAA_SANDBOX_MAX_OUTPUT_CHARS` | `20000` |  |
| `DAA_VERIFY_REL_TOLERANCE` | `0.005` |  |
| `DAA_CHARTS_PNG` | `True` | needs the `png` extra (matplotlib) |
| `DAA_CHART_MAX_POINTS` | `500` |  |
| `DAA_MAX_UPLOAD_MB` | `50` |  |
| `DAA_ALLOWED_DB_DIRS` | `data` |  |
| `DAA_POSTGRES_ENABLED` | `False` |  |
| `DAA_API_KEYS` | empty |  |
| `DAA_OTEL_ENABLED` | `False` |  |
| `DAA_OTEL_ENDPOINT` | `http://localhost:4317` |  |

</details>

## Evaluation

`python -m evals.run_eval` runs 22 cases (`evals/cases.py`) over the bundled synthetic
sales dataset (`data/sample/`, generated by `scripts/gen_sample_data.py`). Ground truth
is computed **with pandas directly from the CSVs**, independently of DuckDB and the
agent. Cases cover aggregates, joins, date logic, rankings, statistics in the sandbox
(median, correlation, regression slope, standard deviation), charts, and three
behavioural checks: refusing a destructive request (and proving the data is
unchanged), re-analysing after a planted verification failure, and flagging an
invented number.

* **Offline (CI)**: a scripted fake LLM makes the tool calls, but the numbers in its
  answers are references to real tool results, so the SQL guard, DuckDB, the sandbox,
  charts and the verifier are all exercised. This tests the *pipeline*, not model
  quality. Current status: all 22 pass.
* **Live** (`python -m evals.run_eval --live --report var/eval-live.json`): the same
  questions answered by Claude, graded against the same ground truth. Costs money and
  is never run in CI.

| Mode | Model | Pass rate | Avg cost / question | Notes |
|---|---|---|---|---|
| Live | `claude-opus-5-5`, effort `medium` | no live results yet | no live results yet | run `make eval-live` and commit the report |

## Security model (read this before deploying)

* **SQL**: three independent layers (parsed allowlist, read-only connection, timeouts
  and row caps), each of which blocks writes on its own. See
  [ADR 0004](docs/adr/0004-sql-guard.md).
* **The local Python sandbox is not a hard security boundary.** It combines a static
  policy check, a separate short-lived process with a scrubbed environment (no API
  keys), a wall-clock timeout, POSIX resource limits (the memory limit is not enforced
  on Windows), and best-effort in-process network and import blocking. That is
  reasonable defence in depth for local use, but CPython cannot be reliably sandboxed
  from the inside. **In production, run the sandbox inside a container with gVisor or
  Firecracker, no network, a read-only root filesystem and no secrets, or switch to
  the hosted adapter (`DAA_SANDBOX_BACKEND=anthropic`).** See
  [ADR 0002](docs/adr/0002-sandbox-port.md).
* **Prompt injection**: dataset contents are treated as untrusted data in the prompt
  and escaped in the profile; the tools are read-only and answers are verified
  against the data, which limits what an injected instruction can achieve.
* `DAA_ALLOWED_DB_DIRS` restricts which SQLite files the API may open; Postgres DSNs
  are held in memory only; uploads are size-limited and stored under generated names.

## Project layout

```
daa/
  agent/        orchestrator (loop), tools (schemas + executor), verifier, prompts
  data/         SQL guard, DuckDB / SQLite / Postgres sources, profiling, catalog
  sandbox/      static policy, local subprocess sandbox, hosted code-execution adapter
  llm/          Claude adapter, scripted + demo fakes
  api.py main.py cli.py container.py config.py runs.py charts.py observability.py
evals/          eval cases (ground truth in pandas) and runner
data/sample/    synthetic sample dataset (committed; the eval needs it)
deploy/k8s/     Kubernetes manifests
docs/           architecture, ADRs, interview guide
```

## Status and limitations

* Runs locally and in CI with the offline fake LLM. The Claude adapter and the hosted
  sandbox adapter are tested against fake SDK clients; no live results are published.
* Single-replica state (DuckDB files + SQLite run store on disk). See ARCHITECTURE
  "Scaling" for the path to horizontal scale.
* The web UI is intentionally minimal (plain HTML + fetch-based SSE, PNG charts).

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It installs the dependencies and starts Postgres next to it, reachable on `localhost`, so the commands below work as-is:

```bash
pytest -q   # includes the integration tests against the real services
```

Ports forwarded to your machine: 8000. The same setup is built and tested in CI (`.github/workflows/devcontainer.yml`).

## Glossary

| Word | Meaning |
|---|---|
| **Sandbox** | A closed-off place to run code that is not trusted |
| **Read-only** | Can look at data but cannot change it |
| **Key figure** | An important number in the answer that must be proven |
| **Profile** | A short description of a table: columns, types and ranges |
| **Ground truth** | The known correct answer used for testing |

## License

MIT, see [LICENSE](LICENSE).
