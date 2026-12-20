"""Offline LLM adapters: no network, fully deterministic.

``ScriptedLLM`` replays a script of tool calls. Script inputs may reference the
results of earlier tool calls, so the *pipeline* (SQL guard, execution, sandbox,
verification) is exercised for real; only the model's choices are scripted:

    {"$ref": "c1", "path": ["rows", 0, "revenue"]}         -> a value from call c1's result
    {"$fmt": "Revenue was {v:,.2f}", "args": {"v": <ref>}}  -> formatted text

The turn to play is derived from the number of assistant messages already in the
conversation, so a ScriptedLLM is stateless and can be reused across runs.

``DemoLLM`` is the default ``DAA_LLM_PROVIDER=fake`` model for the API/CLI demo: it
counts rows in the first table and submits that, clearly labelled as a demo.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from daa.domain import Usage
from daa.ports import LLMResponse, ToolCall


@dataclass
class ScriptTurn:
    calls: list[dict[str, Any]] = field(default_factory=list)  # {"id", "name", "input"}
    text: str = ""
    stop_reason: str | None = None  # override, e.g. "refusal" / "max_tokens"


def _tool_results(messages: list[dict[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for m in messages:
        if m["role"] != "user" or not isinstance(m["content"], list):
            continue
        for block in m["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                try:
                    payload = json.loads(block["content"])
                except (TypeError, ValueError):
                    payload = block["content"]
                if isinstance(payload, dict) and "columns" in payload and "rows" in payload:
                    payload = {
                        **payload,
                        "rows": [dict(zip(payload["columns"], r, strict=False)) for r in payload["rows"]],
                    }
                found[block["tool_use_id"]] = payload
    return found


def resolve(value: Any, results: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        if "$ref" in value:
            cur: Any = results[value["$ref"]]
            for key in value.get("path", []):
                cur = cur[key]
            if "round" in value and isinstance(cur, int | float):
                cur = round(cur, int(value["round"]))
            return cur
        if "$fmt" in value:
            args = {k: resolve(v, results) for k, v in value.get("args", {}).items()}
            return str(value["$fmt"]).format(**args)
        return {k: resolve(v, results) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, results) for v in value]
    return value


def _approx_tokens(obj: Any) -> int:
    return max(1, len(json.dumps(obj, default=str)) // 4)


class ScriptedLLM:
    def __init__(self, script: list[ScriptTurn], model: str = "fake-scripted") -> None:
        self.script = script
        self.model = model

    def complete(self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> LLMResponse:
        turn_index = sum(1 for m in messages if m["role"] == "assistant")
        usage = Usage(input_tokens=_approx_tokens([system, tools, messages]))
        if turn_index >= len(self.script):
            text = "Script exhausted."
            return LLMResponse("end_turn", text, [], [{"type": "text", "text": text}], usage, self.model)
        turn = self.script[turn_index]
        results = _tool_results(messages)
        calls = [ToolCall(id=c["id"], name=c["name"], input=resolve(c["input"], results)) for c in turn.calls]
        content: list[dict[str, Any]] = []
        if turn.text:
            content.append({"type": "text", "text": turn.text})
        content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
        usage.output_tokens = _approx_tokens(content)
        stop = turn.stop_reason or ("tool_use" if calls else "end_turn")
        return LLMResponse(
            stop_reason=stop,
            text=turn.text,
            tool_calls=calls if stop in ("tool_use", "max_tokens") else [],
            assistant_content=content,
            usage=usage,
            model=self.model,
            refusal_category="cyber" if stop == "refusal" else None,
        )


_TABLE_RE = re.compile(r'<table name="([^"]+)"')


class DemoLLM:
    """Deterministic stand-in so the API and CLI work with no API key."""

    model = "fake-demo"

    def complete(self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> LLMResponse:
        first = messages[0]["content"] if isinstance(messages[0]["content"], str) else ""
        tables = _TABLE_RE.findall(first)
        table = tables[0] if tables else "data"
        quoted = '"' + table.replace('"', '""') + '"'
        script = [
            ScriptTurn(
                calls=[
                    {
                        "id": "demo_plan",
                        "name": "write_plan",
                        "input": {"steps": [f"Count the rows in {table}", "Report the count"]},
                    },
                    {
                        "id": "demo_q1",
                        "name": "query_database",
                        "input": {"purpose": "row count", "sql": f"SELECT COUNT(*) AS row_count FROM {quoted}"},
                    },
                ]
            ),
            ScriptTurn(
                calls=[
                    {
                        "id": "demo_submit",
                        "name": "submit_answer",
                        "input": {
                            "answer": {
                                "$fmt": "Table `{t}` has {n} rows. (Offline demo model: set "
                                "DAA_LLM_PROVIDER=claude for real analysis of your question.)",
                                "args": {"t": table, "n": {"$ref": "demo_q1", "path": ["rows", 0, "row_count"]}},
                            },
                            "key_figures": [
                                {
                                    "label": f"rows in {table}",
                                    "value": {"$ref": "demo_q1", "path": ["rows", 0, "row_count"]},
                                    "unit": "rows",
                                    "source_call_id": "demo_q1",
                                    "check_sql": f"SELECT SUM(1) FROM {quoted}",
                                }
                            ],
                            "caveats": ["Generated by the offline demo model, not by Claude."],
                        },
                    }
                ]
            ),
        ]
        return ScriptedLLM(script, model=self.model).complete(system=system, tools=tools, messages=messages)
