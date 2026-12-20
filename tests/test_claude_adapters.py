"""Claude adapters tested against a fake SDK client: request shape and response handling.
No test in this suite calls the real API."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import pandas as pd

from daa.llm.claude import FALLBACK_BETA, ClaudeLLM, to_llm_response
from daa.sandbox.anthropic_exec import RESULT_MARKER, AnthropicCodeExecutionSandbox


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.responses.pop(0)


class FakeFiles:
    def __init__(self) -> None:
        self.uploads: list[Any] = []

    def upload(self, *, file: Any) -> Any:
        self.uploads.append(file)
        return NS(id=f"file_{len(self.uploads)}")


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.beta = NS(messages=FakeMessages(responses))
        self.files = FakeFiles()


def _usage(**kw: int) -> NS:
    base = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 0}
    base.update(kw)
    return NS(**base)


def _message(content: list[Any], stop_reason: str = "tool_use", **extra: Any) -> NS:
    return NS(content=content, stop_reason=stop_reason, usage=_usage(), model="claude-opus-5-5", **extra)


TOOLS = [
    {"name": "a", "description": "d", "input_schema": {"type": "object"}, "strict": True},
    {"name": "b", "description": "d", "input_schema": {"type": "object"}, "strict": True},
]


def test_request_follows_api_conventions() -> None:
    client = FakeClient([_message([NS(type="text", text="hi")], stop_reason="end_turn")])
    llm = ClaudeLLM("claude-opus-5-5", effort="medium", max_tokens=16000, client=client)
    llm.complete(system="SYS", tools=TOOLS, messages=[{"role": "user", "content": "q"}])
    kw = client.beta.messages.calls[0]

    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["system"] == [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]
    assert kw["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in kw["tools"][0] and "cache_control" not in TOOLS[-1]  # caller's list untouched
    assert all(t["strict"] for t in kw["tools"])
    for forbidden in ("temperature", "top_p", "top_k", "budget_tokens"):
        assert forbidden not in kw
    assert kw["messages"][-1]["role"] == "user"  # never an assistant prefill


def test_response_normalisation_keeps_raw_blocks() -> None:
    thinking = NS(type="thinking", thinking="", signature="s")
    tool = NS(type="tool_use", id="toolu_1", name="query_database", input={"purpose": "p", "sql": "SELECT 1"})
    resp = to_llm_response(_message([thinking, NS(type="text", text="plan"), tool]), "claude-opus-5-5")
    assert resp.stop_reason == "tool_use"
    assert resp.assistant_content[0] is thinking  # passed back verbatim on the next turn
    assert resp.text == "plan"
    assert resp.tool_calls[0].name == "query_database" and resp.tool_calls[0].input["sql"] == "SELECT 1"
    assert resp.usage.cache_read_tokens == 50


def test_refusal_category_is_read_from_stop_details() -> None:
    msg = _message([], stop_reason="refusal", stop_details=NS(type="refusal", category="cyber", explanation=None))
    resp = to_llm_response(msg, "claude-opus-5-5")
    assert resp.stop_reason == "refusal" and resp.refusal_category == "cyber"


def test_hosted_code_execution_sandbox_request_and_parsing() -> None:
    result_block = NS(
        type="bash_code_execution_tool_result",
        content=NS(
            type="bash_code_execution_result",
            stdout=f'n=3\n{RESULT_MARKER} {{"mean": 2.0}}\n',
            stderr="",
            return_code=0,
        ),
    )
    client = FakeClient(
        [
            _message([NS(type="server_tool_use")], stop_reason="pause_turn"),
            _message([result_block, NS(type="text", text="done")], stop_reason="end_turn"),
        ]
    )
    sbx = AnthropicCodeExecutionSandbox(model="claude-opus-5-5", client=client)
    res = sbx.run("result = {'mean': float(df.x.mean())}", {"df": pd.DataFrame({"x": [1, 2, 3]})})

    assert res.ok and res.result == {"mean": 2.0} and res.stdout == "n=3"
    assert res.usage is not None and res.usage.input_tokens == 200  # both turns accounted
    name, data, mime = client.files.uploads[0]
    assert name == "df.csv" and mime == "text/csv" and data.startswith(b"x\n1\n")
    first = client.beta.messages.calls[0]
    assert first["tools"] == [{"type": "code_execution_20260521", "name": "code_execution"}]
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert {"type": "container_upload", "file_id": "file_1"} in first["messages"][0]["content"]
    # pause_turn: the paused assistant content is sent back to resume
    assert client.beta.messages.calls[1]["messages"][-1]["role"] == "assistant"


def test_hosted_sandbox_reports_errors_and_refusals() -> None:
    err_block = NS(
        type="bash_code_execution_tool_result",
        content=NS(
            type="bash_code_execution_result", stdout="", stderr="Traceback ... ZeroDivisionError", return_code=1
        ),
    )
    client = FakeClient([_message([err_block], stop_reason="end_turn"), _message([], stop_reason="refusal")])
    sbx = AnthropicCodeExecutionSandbox(model="claude-opus-5-5", client=client)
    failed = sbx.run("result = 1/0", {})
    assert not failed.ok and "ZeroDivisionError" in (failed.error or "")
    refused = sbx.run("result = 1", {})
    assert not refused.ok and "declined" in (refused.error or "")
