# Interview guide

How to present this project, the trade-offs behind it, and questions to expect.

## The 60-second pitch

> "It's an AI data analyst: you upload a CSV or point it at a database, ask a question
> in plain English, and get back the SQL it ran, any Python analysis, charts, and a
> written answer. Under the hood it's a Claude agent with three tools (SQL, a Python
> sandbox and charts) in a loop I wrote myself so every step is traced, bounded and
> checked. The part I'm proudest of is the verification step: the model has to cite
> which tool call produced each key number and give an independent SQL query for it;
> plain code then re-runs that query and checks the numbers before the answer is
> accepted. If they disagree, the agent is sent back to re-analyze. Safety is layered:
> parsed SQL allowlist plus read-only connections, a resource-limited subprocess for
> Python, and an offline eval with ground truth computed independently in pandas that
> runs in CI with a scripted fake model."

## Walk-through order (whiteboard)

1. Draw the flow: question -> orchestrator -> {SQL, Python, chart} -> verifier -> answer.
2. Zoom into one loop iteration: model turn, `stop_reason` check, assistant content
   appended verbatim, tool inputs validated, results returned in one message.
3. Safety layers for SQL (parse/allowlist, read-only connection, timeouts/row caps)
   and for Python (policy, subprocess limits, scrubbed env; not a hard boundary).
4. Verification and the bounded re-analysis loop.
5. Testing strategy: ports + fakes, scripted LLM whose answers reference real tool
   results, eval with independent ground truth.
6. What changes for production (state, sandbox isolation, queue for long runs).

## Key design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Own loop, not a framework (ADR 0001) | Need per-step tracing, budgets, input validation and verifier feedback | We own protocol details (thinking blocks, tool_result batching, stop reasons) |
| Sandbox port with local + hosted adapters (ADR 0002) | Same tool contract, swap isolation level by config | Local adapter is not a hard boundary; hosted adds latency/tokens and sends rows to the API |
| DuckDB for uploads (ADR 0003) | Fast analytics, good type inference, rich SQL | File-per-dataset limits horizontal scaling until data moves to object storage |
| Parsed SQL allowlist (ADR 0004) | Regex filters are bypassable; read-only alone doesn't stop file reads | Some valid SQL rejected; blocklists need upkeep |
| Deterministic verifier (ADR 0005) | Catches invented/mis-copied numbers cheaply | Can't detect a misread question if both queries answer it the same wrong way |
| Python data only via guarded SQL inputs | One choke point for data access; sandbox never sees credentials | Large raw pulls are capped; the model must aggregate in SQL first |
| Non-streaming model calls, SSE per step | The loop needs whole turns to validate and trace | No token-by-token typing effect in the UI |
| Static system prompt, profile in the user turn | Prompt cache hits across every question and dataset | The profile is re-sent per question (cached within a run) |

## Likely questions (with short answers)

**Why not just give the model a Python REPL with a DB connection?**
One choke point. All data access goes through the SQL guard and read-only
connections, so the sandbox never holds credentials and a bypass of the Python policy
still cannot write to the database.

**How do you stop the model from running `DROP TABLE`?**
Three layers: the sqlglot allowlist rejects anything that is not a single query over
known tables; connections are read-only (and DuckDB has external access disabled);
statement timeouts and row caps bound cost. Any one layer blocks writes. There is an
eval case that asks the agent to delete data and checks the row count afterwards.

**Is the Python sandbox secure?**
It is defence in depth, not a security boundary: an AST policy, a separate process
with a scrubbed environment and timeouts, rlimits on POSIX, best-effort network and
import blocking. In production I'd run it in gVisor/Firecracker with no network, or
use the hosted code-execution adapter. I'd rather say that than over-claim.

**What happens if the model invents a number?**
If it is a key figure, the verifier fails it (`value_not_in_source` or
`check_mismatch`) and sends the model back. If it is in the prose, it's flagged as an
untraceable number. Both are visible in the run record and the API response.

**How do you evaluate an agent whose outputs vary?**
Ground truth is computed with pandas straight from the CSVs, independent of DuckDB and
the agent. Offline, a scripted model makes the tool calls but its final numbers are
*references to real tool results*, so the SQL guard, DuckDB, sandbox and verifier are
genuinely exercised in CI. `--live` runs the same questions against Claude and grades
the key figure (or a number in the text) against ground truth. I have not published
live results yet; the README table says so.

**How do you control cost?**
Per-question budgets (steps, tool calls, dollars), prompt caching (static system
prompt and tools, plus automatic caching of the growing conversation), `effort`
configurable (default `medium`), and per-run token and cost accounting from the API's
usage fields, priced by the model that actually served the turn.

**What if Claude refuses?**
`stop_reason` is checked before content. The request opts into server-side fallback
(`fallbacks="default"`), so a classifier decline is retried on a fallback model inside
the same call; if the whole chain declines, the run ends as `refused` with the
category, and nothing is executed.

**Why are thinking blocks passed back?**
With adaptive thinking and tools, the assistant turn's content (including thinking
blocks) must be returned unchanged on the next request so the model keeps its
reasoning across tool calls. There's a test that asserts the block is echoed
byte-for-byte.

**How would you scale it?**
Move the run store to Postgres and datasets to Parquet on object storage, run the
agent loop in workers fed by a queue with clients subscribing to run events, put the
sandbox on dedicated gVisor nodes, add per-tenant isolation and budgets.

**What would you build next?**
Semantic layer / metric definitions so "revenue" means one thing; caching of query
results per dataset version; a judge-free "answer matches question" check (e.g.
requiring the model to restate the question as a metric spec); and publishing live
eval results with confidence intervals.

## Numbers you can quote honestly

* Offline eval: 22 cases over the bundled synthetic dataset, 100% pass in CI (scripted
  model, so this measures the pipeline, not model quality).
* Test suite size: see `pytest -q`.
* Live model accuracy: **not measured yet**. Do not quote a number until
  `python -m evals.run_eval --live` has been run and the report is committed.
