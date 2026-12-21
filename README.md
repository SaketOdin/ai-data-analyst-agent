# AI Data Analyst Agent

Upload a CSV or connect a database, ask a question in plain English, and get back the
**SQL** it ran, the **Python analysis**, **charts**, and a written answer in which
**every key number is verified** against the data before you see it.

Built to demonstrate AI engineering and system design: a Claude agent with tool
calling, sandboxed code execution, a deterministic verification step, layered SQL
safety, per-question budgets and cost accounting, full run tracing, and an offline
eval with independently computed ground truth.

![CI](https://github.com/SaketOdin/ai-data-analyst-agent/actions/workflows/ci.yml/badge.svg)

## How it works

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

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer).

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It installs the dependencies and starts Postgres next to it, reachable on `localhost`, so the commands below work as-is:

```bash
pytest -q   # includes the integration tests against the real services
```

Ports forwarded to your machine: 8000. The same setup is built and tested in CI (`.github/workflows/devcontainer.yml`).

## License

MIT, see [LICENSE](LICENSE).
