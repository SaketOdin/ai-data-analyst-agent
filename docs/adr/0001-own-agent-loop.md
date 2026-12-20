# ADR 0001: A hand-written tool-use loop instead of an agent framework

**Status:** accepted

## Context

The agent needs a plan -> tools -> interpret -> answer loop. Options: an agent
framework (LangGraph, CrewAI, ...), the Anthropic SDK's tool runner, Anthropic
Managed Agents (hosted loop and sandbox), or our own loop over the Messages API.

Requirements that drive the choice:

* every step must be **observable**: streamed to the client as it happens and stored
  in a run record with inputs, outputs, tokens and latency;
* the loop must be **bounded** by steps, tool calls, cost and re-analysis rounds;
* tool inputs must be **checked** before execution, and the final answer must pass a
  verifier that can send the model back with feedback;
* the loop must run **offline** in tests and CI against a scripted model.

## Decision

Own the loop (`daa/agent/orchestrator.py`, about 150 lines) over a small `LLM` port.
The Claude adapter calls `client.beta.messages.create` directly.

## Consequences

* Full control of the four requirements above, with no framework abstractions to
  work around; the loop is short enough to read in one sitting.
* We must get the protocol details right ourselves: pass assistant content back
  verbatim (thinking blocks included), return every tool result in one user message,
  handle `refusal` / `max_tokens` / `pause_turn`. These are covered by tests.
* No built-in persistence or retries beyond the SDK's own; we add what we need.
* Managed Agents would remove the loop and sandbox hosting entirely and is a good fit
  for open-ended agents. It is not used here because the per-step verification and
  the offline, scripted CI are the point of the project, and because datasets live
  next to the API. Revisit if the sandbox becomes the main operational burden.
