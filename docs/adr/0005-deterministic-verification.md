# ADR 0005: Deterministic verification of the answer's numbers

**Status:** accepted

## Context

The main failure mode of LLM data analysts is a confident answer with a wrong or
invented number. Asking a second LLM to "check" the answer is expensive and shares the
same failure mode.

## Decision

The final answer is a structured `submit_answer` call with `key_figures`, each naming
the tool call that produced it (`source_call_id`) and an independent `check_sql`.
`daa/agent/verifier.py` then, in plain code:

* checks the figure appears (allowing for display rounding) in the cited tool output;
* rejects a `check_sql` that is the same query as the source (normalised with sqlglot);
* runs `check_sql` through the SQL guard and compares its first numeric value;
* looks for every other number in the answer text across all tool outputs and flags
  untraceable ones as warnings.

Errors are sent back to the model as the `submit_answer` tool result, up to
`agent_max_reanalysis` times. After that the answer is returned with its failed
verification visible, never silently.

## Consequences

* Cheap (one extra SQL query per figure), deterministic and unit-testable.
* Catches transcription errors, invented numbers and some logic errors (when the
  independent query is genuinely different). It cannot prove the *question* was
  interpreted correctly: two queries can agree and both answer the wrong question.
* The model must cooperate by citing sources; prose-only answers are accepted but
  marked `unverified`.
* Display-rounding tolerance and percent/fraction scaling are heuristics and are the
  main source of false positives; they are covered by tests.
