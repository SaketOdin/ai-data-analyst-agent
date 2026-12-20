from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from daa.agent.orchestrator import Orchestrator
from daa.config import Settings
from daa.data.duckdb_source import DuckDBSource
from daa.domain import DatasetInfo, Usage
from daa.llm.fake import ScriptedLLM, ScriptTurn
from daa.ports import LLMError, LLMResponse, SandboxResult, ToolCall
from tests.conftest import make_settings


class InstantSandbox:
    """Sandbox double: records calls, returns a fixed result."""

    name = "instant"

    def __init__(self, result: Any = None) -> None:
        self.calls: list[tuple[str, dict[str, pd.DataFrame]]] = []
        self.result = result

    def run(self, code: str, inputs: dict[str, pd.DataFrame]) -> SandboxResult:
        self.calls.append((code, inputs))
        return SandboxResult(ok=True, result=self.result)


def _orch(llm: Any, tmp_path: Path, sandbox: Any = None, **settings: Any) -> Orchestrator:
    s: Settings = make_settings(tmp_path, **settings)
    return Orchestrator(llm=llm, sandbox=sandbox or InstantSandbox(), settings=s, artifacts_dir=tmp_path)


def _q(cid: str, sql: str) -> dict[str, Any]:
    return {"id": cid, "name": "query_database", "input": {"purpose": "p", "sql": sql}}


def _submit(value: Any, check: str | None, cid: str = "s1", text: str = "Answer.") -> dict[str, Any]:
    return {
        "id": cid,
        "name": "submit_answer",
        "input": {
            "answer": text,
            "key_figures": [{"label": "n", "value": value, "unit": "", "source_call_id": "c1", "check_sql": check}],
            "caveats": [],
        },
    }


N_REF = {"$ref": "c1", "path": ["rows", 0, "n"]}


def test_happy_path_produces_full_trace(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [
            ScriptTurn(
                calls=[
                    {"id": "p1", "name": "write_plan", "input": {"steps": ["count", "verify"]}},
                    _q("c1", "SELECT COUNT(*) AS n FROM orders"),
                ]
            ),
            ScriptTurn(calls=[_submit(N_REF, "SELECT SUM(1) FROM orders", text="There are 2,400 orders.")]),
        ]
    )
    events = list(_orch(llm, tmp_path).run(duck_info, duck, "How many orders?"))
    types = [e.type for e in events]
    assert types[0] == "run_started" and types[-1] == "final"
    assert types.index("plan") < types.index("tool_call") < types.index("tool_result") < types.index("verification")

    from daa.domain import RunRecord

    run = RunRecord.model_validate(events[-1].data)
    assert run.status == "completed" and run.verification.status == "passed"
    assert run.plan == ["count", "verify"]
    assert run.answer is not None and run.answer.key_figures[0].value == 2400
    assert run.llm_calls == 2 and run.tool_calls == 1
    kinds = [s.kind for s in run.steps]
    assert kinds.count("llm") == 2 and "plan" in kinds and "tool" in kinds and "verify" in kinds
    tool_step = next(s for s in run.steps if s.kind == "tool")
    assert tool_step.input["sql"] == "SELECT COUNT(*) AS n FROM orders"
    assert tool_step.output["rows"] == [[2400]]
    assert run.usage.input_tokens > 0  # token accounting is accumulated per turn


class SpyLLM:
    """Returns a thinking block + tool call, then submits; records every request."""

    model = "spy"

    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []
        self.thinking_block = {"type": "thinking", "thinking": "", "signature": "sig-abc"}

    def complete(self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> LLMResponse:
        import copy

        self.requests.append(copy.deepcopy(messages))
        if len(self.requests) == 1:
            calls = [
                ToolCall("c1", "query_database", {"purpose": "p", "sql": "SELECT COUNT(*) AS n FROM orders"}),
                ToolCall("c2", "query_database", {"purpose": "p", "sql": "SELECT COUNT(*) AS m FROM customers"}),
            ]
            content = [self.thinking_block] + [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls
            ]
            return LLMResponse("tool_use", "", calls, content, Usage(input_tokens=10), self.model)
        text = "done"
        return LLMResponse("end_turn", text, [], [{"type": "text", "text": text}], Usage(), self.model)


def test_assistant_content_passed_back_unchanged_and_parallel_results_batched(
    duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path
) -> None:
    spy = SpyLLM()
    list(_orch(spy, tmp_path).run(duck_info, duck, "q"))
    second = spy.requests[1]
    assistant = second[1]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0] == spy.thinking_block  # thinking block preserved verbatim
    tool_results = second[2]
    assert tool_results["role"] == "user"
    assert [b["tool_use_id"] for b in tool_results["content"]] == ["c1", "c2"]  # one message, all results


def test_refusal_stops_the_run(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    llm = ScriptedLLM([ScriptTurn(stop_reason="refusal")])
    run = _orch(llm, tmp_path).run_to_completion(duck_info, duck, "q")
    assert run.status == "refused" and "cyber" in (run.error or "")
    assert run.tool_calls == 0


def test_max_tokens_with_partial_tool_call_is_not_executed(
    duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path
) -> None:
    llm = ScriptedLLM(
        [
            ScriptTurn(calls=[_q("c1", "SELECT COUNT(*) AS n FROM orders")], stop_reason="max_tokens"),
            ScriptTurn(calls=[_q("c1", "SELECT COUNT(*) AS n FROM orders")]),
            ScriptTurn(calls=[_submit(N_REF, "SELECT SUM(1) FROM orders")]),
        ]
    )
    run = _orch(llm, tmp_path).run_to_completion(duck_info, duck, "q")
    assert run.status == "completed"
    assert run.tool_calls == 1  # the truncated call was answered with an error, not run


def test_step_budget(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    looping = ScriptedLLM([ScriptTurn(calls=[_q(f"c{i}", "SELECT 1 AS x")]) for i in range(10)])
    run = _orch(looping, tmp_path, agent_max_steps=3).run_to_completion(duck_info, duck, "q")
    assert run.status == "budget_exhausted" and "step budget" in (run.error or "")
    assert run.llm_calls == 3


def test_tool_call_budget(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    llm = ScriptedLLM([ScriptTurn(calls=[_q(f"c{i}", "SELECT 1 AS x") for i in range(5)])])
    run = _orch(llm, tmp_path, agent_max_tool_calls=2, agent_max_steps=2).run_to_completion(duck_info, duck, "q")
    assert run.tool_calls == 2


class PricedLLM(ScriptedLLM):
    def complete(self, **kw: Any) -> LLMResponse:
        resp = super().complete(**kw)
        resp.usage = Usage(input_tokens=200_000, output_tokens=10_000)
        resp.model = "claude-opus-5-5"
        return resp


def test_cost_accounting_and_cost_budget(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    llm = PricedLLM([ScriptTurn(calls=[_q(f"c{i}", "SELECT 1 AS x")]) for i in range(10)])
    run = _orch(llm, tmp_path, agent_max_cost_usd=2.0).run_to_completion(duck_info, duck, "q")
    # each turn: 200k * $4/M + 10k * $20/M = $1.00
    assert run.status == "budget_exhausted" and "cost budget" in (run.error or "")
    assert run.llm_calls == 2 and abs(run.cost_usd - 2.0) < 1e-9


def test_invalid_tool_input_is_reported_not_executed(
    duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path
) -> None:
    llm = ScriptedLLM(
        [
            ScriptTurn(calls=[{"id": "c0", "name": "query_database", "input": {"sql": "SELECT 1"}}]),  # no purpose
            ScriptTurn(calls=[{"id": "c9", "name": "drop_everything", "input": {}}]),
            ScriptTurn(calls=[_q("c1", "SELECT COUNT(*) AS n FROM orders")]),
            ScriptTurn(calls=[_submit(N_REF, "SELECT SUM(1) FROM orders")]),
        ]
    )
    run = _orch(llm, tmp_path).run_to_completion(duck_info, duck, "q")
    errors = [s for s in run.steps if s.kind == "tool" and s.is_error]
    assert any("purpose" in str(s.output) for s in errors)
    assert any("unknown tool" in str(s.output) for s in errors)
    assert run.status == "completed" and run.tool_calls == 1


def test_guard_rejection_is_fed_back_to_model(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [
            ScriptTurn(calls=[_q("c0", "DROP TABLE orders")]),
            ScriptTurn(calls=[_q("c1", "SELECT COUNT(*) AS n FROM orders")]),
            ScriptTurn(calls=[_submit(N_REF, "SELECT SUM(1) FROM orders")]),
        ]
    )
    run = _orch(llm, tmp_path).run_to_completion(duck_info, duck, "q")
    rejected = run.tool_step("c0")
    assert rejected is not None and rejected.is_error and "not_select" in rejected.output["error"]
    assert duck.execute_trusted("SELECT COUNT(*) FROM orders").rows[0][0] == 2400


def test_reanalysis_is_bounded(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    wrong = [ScriptTurn(calls=[_submit(1.0, "SELECT SUM(1) FROM orders", cid=f"s{i}")]) for i in range(5)]
    llm = ScriptedLLM([ScriptTurn(calls=[_q("c1", "SELECT COUNT(*) AS n FROM orders")]), *wrong])
    run = _orch(llm, tmp_path, agent_max_reanalysis=2).run_to_completion(duck_info, duck, "q")
    assert run.reanalysis_count == 2
    assert run.status == "completed" and run.verification.status == "failed"  # surfaced, not hidden


def test_prose_answer_without_submit_is_marked_unverified(
    duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path
) -> None:
    llm = ScriptedLLM([ScriptTurn(text="I think about 2,400."), ScriptTurn(text="About 2,400 orders.")])
    run = _orch(llm, tmp_path).run_to_completion(duck_info, duck, "q")
    assert run.status == "completed" and run.verification.status == "unverified"
    assert run.llm_calls == 2  # one nudge to call submit_answer, then accepted


def test_run_python_inputs_flow_through_sql_guard(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    sbx = InstantSandbox(result={"mean": 1.0})
    llm = ScriptedLLM(
        [
            ScriptTurn(
                calls=[
                    {
                        "id": "c1",
                        "name": "run_python",
                        "input": {
                            "purpose": "p",
                            "code": "result = {'mean': df.revenue.mean()}",
                            "inputs": [{"name": "df", "sql": "SELECT revenue FROM orders"}],
                        },
                    }
                ]
            ),
            ScriptTurn(
                calls=[
                    {
                        "id": "c2",
                        "name": "run_python",
                        "input": {
                            "purpose": "p",
                            "code": "result = 1",
                            "inputs": [{"name": "x", "sql": "DELETE FROM orders"}],
                        },
                    }
                ]
            ),
        ]
    )
    run = _orch(llm, tmp_path, sandbox=sbx).run_to_completion(duck_info, duck, "q")
    assert len(sbx.calls) == 1
    assert len(sbx.calls[0][1]["df"]) == 2400
    bad = run.tool_step("c2")
    assert bad is not None and bad.is_error and "guard" in bad.output["error"]


class FailingLLM:
    model = "broken"

    def complete(self, **kw: Any) -> LLMResponse:
        raise LLMError("connection error: boom", retryable=True)


def test_llm_errors_end_the_run_cleanly(duck: DuckDBSource, duck_info: DatasetInfo, tmp_path: Path) -> None:
    events = list(_orch(FailingLLM(), tmp_path).run(duck_info, duck, "q"))
    assert [e.type for e in events][-2:] == ["error", "final"]
    assert events[-1].data["status"] == "failed"
