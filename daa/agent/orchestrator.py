"""The agent orchestrator: a manual, bounded, fully traced tool-use loop.

Why a hand-written loop rather than an agent framework or the SDK tool runner
(docs/adr/0001-own-agent-loop.md): every step must be *observable* (streamed to the
client and stored in the run record), *bounded* (steps, tool calls, cost,
re-analysis rounds) and *checkable* (tool inputs validated before execution, the
final answer verified before it is accepted). The loop is ~150 lines; owning it is
cheaper than working around a framework.

One iteration:

    model turn -> check stop_reason -> append assistant content unchanged
               -> validate + execute each tool call -> one user message of tool_results
               -> (submit_answer?) verify -> accept, or send issues back to re-analyze
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import structlog

from daa.agent.prompts import SYSTEM_PROMPT, first_user_message, verification_feedback
from daa.agent.tools import TERMINAL_TOOL, ToolExecutor, ToolOutcome, tool_definitions, validate_input
from daa.agent.verifier import Verifier
from daa.config import Settings
from daa.domain import Answer, DatasetInfo, KeyFigure, RunEvent, RunRecord, utcnow
from daa.observability import LLM_CALLS, LLM_TOKENS, RUN_COST, RUN_LATENCY, RUNS, VERIFICATIONS
from daa.ports import LLM, DataSource, LLMError, LLMResponse, Sandbox, ToolCall
from daa.pricing import cost_usd

log = structlog.get_logger("daa.agent")

_CUT_OFF_NUDGE = (
    "Your previous reply was cut off by the output limit. Continue concisely and finish with submit_answer."
)
_SUBMIT_NUDGE = "Please finish by calling submit_answer with your answer, key figures and caveats."
_BUDGET_NUDGE = "Step budget nearly exhausted: call submit_answer now with what you have established."


def _tool_result(call_id: str, text: str, *, is_error: bool = False) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call_id, "content": text}
    if is_error:
        block["is_error"] = True
    return block


class Orchestrator:
    def __init__(self, *, llm: LLM, sandbox: Sandbox, settings: Settings, artifacts_dir: Path) -> None:
        self.llm = llm
        self.sandbox = sandbox
        self.settings = settings
        self.artifacts_dir = artifacts_dir
        self.tools = tool_definitions(
            max_rows=settings.sql_max_rows,
            max_input_rows=settings.sandbox_max_input_rows,
            max_points=settings.chart_max_points,
            imports=settings.allowed_imports(),
        )

    # ------------------------------------------------------------------ public
    def run(self, info: DatasetInfo, source: DataSource, question: str) -> Iterator[RunEvent]:
        """Run one question, yielding progress events. The last event is ``final``
        and carries the complete run record."""
        s = self.settings
        run = RunRecord(dataset_id=info.dataset_id, question=question, model=self.llm.model)
        bound = log.bind(run_id=run.run_id, dataset_id=info.dataset_id)
        started = time.perf_counter()
        yield RunEvent(type="run_started", run_id=run.run_id, data={"question": question, "model": run.model})

        executor = ToolExecutor(
            source=source,
            sandbox=self.sandbox,
            run=run,
            artifacts_dir=self.artifacts_dir,
            max_rows=s.sql_max_rows,
            max_input_rows=s.sandbox_max_input_rows,
            max_points=s.chart_max_points,
            charts_png=s.charts_png,
        )
        verifier = Verifier(source, rel_tol=s.verify_rel_tolerance)
        messages: list[dict[str, Any]] = [{"role": "user", "content": first_user_message(info, question)}]
        nudged = False

        try:
            while True:
                if run.llm_calls >= s.agent_max_steps:
                    self._stop(run, "budget_exhausted", f"step budget of {s.agent_max_steps} LLM turns exhausted")
                    break
                if run.cost_usd >= s.agent_max_cost_usd:
                    self._stop(run, "budget_exhausted", f"cost budget of ${s.agent_max_cost_usd:.2f} exhausted")
                    break

                resp = self._call_llm(run, messages)
                yield RunEvent(
                    type="llm_turn",
                    run_id=run.run_id,
                    data={
                        "stop_reason": resp.stop_reason,
                        "text": resp.text,
                        "tool_calls": [{"id": c.id, "name": c.name} for c in resp.tool_calls],
                        "usage": resp.usage.model_dump(),
                    },
                )

                # --- stop_reason first, before any content is used ----------------
                if resp.stop_reason == "refusal":
                    category = resp.refusal_category or "unspecified"
                    self._stop(run, "refused", f"the model declined this request (category: {category})")
                    break
                if resp.stop_reason == "pause_turn":
                    messages.append({"role": "assistant", "content": resp.assistant_content})
                    continue
                if resp.stop_reason == "max_tokens" and not resp.tool_calls:
                    messages.append({"role": "assistant", "content": resp.assistant_content})
                    messages.append({"role": "user", "content": _CUT_OFF_NUDGE})
                    continue
                if not resp.tool_calls:
                    if not nudged:
                        nudged = True
                        messages.append({"role": "assistant", "content": resp.assistant_content})
                        messages.append({"role": "user", "content": _SUBMIT_NUDGE})
                        continue
                    # The model insists on answering in prose: accept, clearly marked unverified.
                    run.answer = Answer(text=resp.text)
                    run.verification = verifier.verify(run.answer, run)
                    run.verification.status = "unverified"
                    self._stop(run, "completed", None)
                    break

                # --- tool turn: assistant content goes back verbatim (thinking included)
                messages.append({"role": "assistant", "content": resp.assistant_content})
                results: list[dict[str, Any]] = []
                submitted: ToolCall | None = None
                for call in resp.tool_calls:
                    if resp.stop_reason == "max_tokens":
                        results.append(
                            _tool_result(call.id, "input truncated by the output limit; retry", is_error=True)
                        )
                        continue
                    error = validate_input(call.name, call.input)
                    if error:
                        run.add_step(
                            "tool",
                            name=call.name,
                            tool_call_id=call.id,
                            input=call.input,
                            output={"error": error},
                            is_error=True,
                        )
                        results.append(_tool_result(call.id, error, is_error=True))
                        continue
                    if call.name == "write_plan":
                        run.plan = [str(x) for x in call.input["steps"]][:10]
                        run.add_step("plan", name="write_plan", tool_call_id=call.id, input=call.input)
                        yield RunEvent(type="plan", run_id=run.run_id, data={"steps": run.plan})
                        results.append(_tool_result(call.id, "plan recorded"))
                        continue
                    if call.name == TERMINAL_TOOL:
                        submitted = call
                        continue
                    if run.tool_calls >= s.agent_max_tool_calls:
                        results.append(
                            _tool_result(call.id, "tool-call budget exhausted; call submit_answer now", is_error=True)
                        )
                        continue

                    run.tool_calls += 1
                    yield RunEvent(
                        type="tool_call",
                        run_id=run.run_id,
                        data={"id": call.id, "name": call.name, "input": call.input},
                    )
                    t0 = time.perf_counter()
                    outcome = executor.execute(call.id, call.name, call.input)
                    duration_ms = (time.perf_counter() - t0) * 1000
                    run.add_step(
                        "tool",
                        name=call.name,
                        tool_call_id=call.id,
                        input=call.input,
                        output=outcome.content,
                        is_error=outcome.is_error,
                        duration_ms=duration_ms,
                    )
                    bound.info(
                        "tool_call",
                        tool=call.name,
                        call_id=call.id,
                        is_error=outcome.is_error,
                        ms=round(duration_ms, 1),
                    )
                    yield RunEvent(
                        type="tool_result",
                        run_id=run.run_id,
                        data={
                            "id": call.id,
                            "name": call.name,
                            "is_error": outcome.is_error,
                            "output": _preview(outcome),
                        },
                    )
                    results.append(_tool_result(call.id, outcome.as_text(), is_error=outcome.is_error))

                if submitted is not None:
                    answer = _parse_answer(submitted.input)
                    report = verifier.verify(answer, run)
                    VERIFICATIONS.labels(status=report.status).inc()
                    run.add_step(
                        "verify",
                        name="verify_answer",
                        tool_call_id=submitted.id,
                        input=submitted.input,
                        output=report.model_dump(),
                    )
                    yield RunEvent(type="verification", run_id=run.run_id, data=report.model_dump())
                    if report.status == "failed" and run.reanalysis_count < s.agent_max_reanalysis:
                        run.reanalysis_count += 1
                        feedback = verification_feedback(
                            [i.message if not i.figure else f"{i.figure}: {i.message}" for i in report.errors],
                            s.agent_max_reanalysis - run.reanalysis_count,
                        )
                        results.append(_tool_result(submitted.id, feedback, is_error=True))
                        messages.append({"role": "user", "content": results})
                        continue
                    run.answer = answer
                    run.verification = report
                    self._stop(run, "completed", None)
                    break

                if run.llm_calls == s.agent_max_steps - 1:
                    results.append({"type": "text", "text": _BUDGET_NUDGE})
                messages.append({"role": "user", "content": results})
        except LLMError as e:
            self._stop(run, "failed", str(e))
        except Exception as e:  # noqa: BLE001 - a run must always end with a stored record
            bound.exception("run_crashed")
            self._stop(run, "failed", f"internal error: {type(e).__name__}: {e}")

        elapsed = time.perf_counter() - started
        RUNS.labels(status=run.status).inc()
        RUN_LATENCY.observe(elapsed)
        RUN_COST.observe(run.cost_usd)
        bound.info(
            "run_finished",
            status=run.status,
            llm_calls=run.llm_calls,
            tool_calls=run.tool_calls,
            cost_usd=round(run.cost_usd, 5),
            verification=run.verification.status,
            seconds=round(elapsed, 2),
        )
        if run.status == "failed":
            yield RunEvent(type="error", run_id=run.run_id, data={"error": run.error})
        yield RunEvent(type="final", run_id=run.run_id, data=run.model_dump(mode="json"))

    def run_to_completion(self, info: DatasetInfo, source: DataSource, question: str) -> RunRecord:
        final: dict[str, Any] = {}
        for event in self.run(info, source, question):
            if event.type == "final":
                final = event.data
        return RunRecord.model_validate(final)

    # ------------------------------------------------------------------ helpers
    def _call_llm(self, run: RunRecord, messages: list[dict[str, Any]]) -> LLMResponse:
        t0 = time.perf_counter()
        resp = self.llm.complete(system=SYSTEM_PROMPT, tools=self.tools, messages=messages)
        run.llm_calls += 1
        run.usage = run.usage + resp.usage
        run.cost_usd += cost_usd(resp.model, resp.usage)
        run.model = resp.model
        LLM_CALLS.labels(stop_reason=resp.stop_reason).inc()
        for kind, n in resp.usage.model_dump().items():
            LLM_TOKENS.labels(kind=kind).inc(n)
        run.add_step(
            "llm",
            name=resp.stop_reason,
            output={"text": resp.text[:4000], "tool_calls": [{"id": c.id, "name": c.name} for c in resp.tool_calls]},
            usage=resp.usage,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
        return resp

    @staticmethod
    def _stop(run: RunRecord, status: Any, error: str | None) -> None:
        run.status = status
        run.error = error
        run.finished_at = utcnow()


def _parse_answer(payload: dict[str, Any]) -> Answer:
    return Answer(
        text=str(payload["answer"]),
        key_figures=[KeyFigure(**f) for f in payload["key_figures"]],
        caveats=[str(c) for c in payload["caveats"]],
    )


def _preview(outcome: ToolOutcome) -> dict[str, Any]:
    content = dict(outcome.content)
    if isinstance(content.get("rows"), list) and len(content["rows"]) > 20:
        content["rows"] = content["rows"][:20]
        content["rows_preview_only"] = True
    return content
