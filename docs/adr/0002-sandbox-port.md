# ADR 0002: Python execution behind a Sandbox port: local subprocess by default, hosted code execution as an option

**Status:** accepted

## Context

`run_python` executes model-written code. Running it in the API process is not
acceptable. Options:

1. a local subprocess with OS limits;
2. a container per execution (Docker / gVisor / Firecracker);
3. Anthropic's server-side code execution tool (an Anthropic-hosted container).

## Decision

Define a `Sandbox` port (`run(code, inputs: dict[str, DataFrame]) -> SandboxResult`)
with two adapters:

* `LocalSubprocessSandbox` (default): static AST policy, temp working dir, `python -I`
  with a scrubbed environment, wall-clock timeout, POSIX rlimits (memory, CPU, file
  size, open files), in-process network block and import allowlist, JSON-only output.
* `AnthropicCodeExecutionSandbox` (`DAA_SANDBOX_BACKEND=anthropic`): uploads the
  input DataFrames with the Files API, attaches them as `container_upload` blocks and
  asks Claude to run the code verbatim with the `code_execution_20260521` tool.

Data reaches Python only through `inputs`, each of which is a guarded SQL query.

## Consequences

* **The local sandbox is not a hard security boundary.** CPython cannot be sandboxed
  reliably in-process, and the static policy can be bypassed by a determined attacker.
  It is suitable for local use and demos. Production should run it inside a container
  with gVisor (or Firecracker), no network namespace, a read-only root filesystem and
  no secrets mounted, or use the hosted adapter. The README says this plainly.
* The memory limit is enforced only on POSIX (`RLIMIT_AS`); on Windows it is reported
  as not enforced (`SandboxResult.limits`).
* The hosted adapter gives real isolation without operating anything, at the cost of
  latency, tokens (accounted in the run's cost) and sending input rows to the API. It
  is unit-tested against a fake client only; it has not been run against the live API
  in CI.
* Because both adapters share the tool contract, switching needs no change to the
  agent, the prompts or the traces.
