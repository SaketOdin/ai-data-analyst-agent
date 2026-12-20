"""Tool definitions (JSON schema, ``strict: true``) and the executor that runs them.

Every tool input is validated against its schema with ``jsonschema`` *before* it
runs, even though strict mode should already guarantee it: the executor must not
trust that the provider (or a future streaming parser) delivered a complete,
well-formed input. Failures become ``is_error`` tool results the model can fix.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

from daa.charts import CHART_TYPES, ChartError, build_vega_lite, render_png
from daa.data.sql_guard import SqlGuardError
from daa.domain import Chart, RunRecord, new_id
from daa.observability import SQL_BLOCKED, TOOL_CALLS, TOOL_LATENCY
from daa.ports import DataSource, QueryError, Sandbox

_NULLABLE_STRING = {"type": ["string", "null"]}

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "write_plan": {
        "description": (
            "Record your analysis plan before running any queries: 2-6 short, concrete steps. "
            "Call it once at the start; call it again only if verification sends you back and the plan changes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"steps": {"type": "array", "items": {"type": "string"}}},
            "required": ["steps"],
            "additionalProperties": False,
        },
    },
    "query_database": {
        "description": (
            "Run ONE read-only SQL query (SELECT or WITH ... SELECT) against the dataset and get the rows back. "
            "Only the tables in the dataset profile exist. DDL/DML, multiple statements and file-reading "
            "functions are rejected. At most {max_rows} rows are returned (truncated=true means more exist): "
            "aggregate in SQL instead of pulling raw rows. Use the dialect named in the profile."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "purpose": {"type": "string", "description": "One sentence: what this query establishes."},
                "sql": {"type": "string"},
            },
            "required": ["purpose", "sql"],
            "additionalProperties": False,
        },
    },
    "run_python": {
        "description": (
            "Run Python for statistics, transforms or simple models. Data is provided ONLY through `inputs`: "
            "each input runs a read-only SQL query and is bound to a pandas DataFrame variable with the given "
            "name (max {max_input_rows} rows). `pd`, `np` and `stats` (scipy.stats) are preloaded. Allowed "
            "imports: {imports}. No file, network or process access. Assign the value you want back to a "
            "variable named `result` (scalars, dicts, lists, DataFrames/Series are fine); print() output is "
            "also returned."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "purpose": {"type": "string"},
                "code": {"type": "string"},
                "inputs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Python identifier for the DataFrame."},
                            "sql": {"type": "string"},
                        },
                        "required": ["name", "sql"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["purpose", "code", "inputs"],
            "additionalProperties": False,
        },
    },
    "make_chart": {
        "description": (
            "Create a chart (Vega-Lite spec, plus PNG) from a read-only SQL query whose result has the columns "
            "to plot. chart_type: bar | line | scatter | histogram | table. `y` is required for bar/line/scatter; "
            "`series` (optional) colours by a category column. Aggregate in SQL; at most {max_points} points."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "purpose": {"type": "string"},
                "title": {"type": "string"},
                "chart_type": {"type": "string", "enum": list(CHART_TYPES)},
                "sql": {"type": "string"},
                "x": {"type": "string"},
                "y": _NULLABLE_STRING,
                "series": _NULLABLE_STRING,
            },
            "required": ["purpose", "title", "chart_type", "sql", "x", "y", "series"],
            "additionalProperties": False,
        },
    },
    "submit_answer": {
        "description": (
            "Submit the final answer. It is verified before it is shown to the user: every key figure must "
            "appear in the output of the tool call named in source_call_id, and check_sql - an INDEPENDENT "
            "query (different from the original, e.g. computed another way) that returns the figure as its "
            "first value - is re-run and compared. If verification fails you get the issues back and may "
            "re-analyze. Every number in `answer` should come from a tool result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "description": "Markdown answer for the user, with interpretation."},
                "key_figures": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "value": {"type": "number"},
                            "unit": {"type": "string"},
                            "source_call_id": {"type": "string"},
                            "check_sql": _NULLABLE_STRING,
                        },
                        "required": ["label", "value", "unit", "source_call_id", "check_sql"],
                        "additionalProperties": False,
                    },
                },
                "caveats": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["answer", "key_figures", "caveats"],
            "additionalProperties": False,
        },
    },
}

TERMINAL_TOOL = "submit_answer"


def tool_definitions(
    *, max_rows: int, max_input_rows: int, max_points: int, imports: frozenset[str]
) -> list[dict[str, Any]]:
    """Tool list for the Messages API. Deterministic (sorted, fixed order) so the cached prefix is stable."""
    fmt = {
        "max_rows": max_rows,
        "max_input_rows": max_input_rows,
        "max_points": max_points,
        "imports": ", ".join(sorted(imports)),
    }
    return [
        {
            "name": name,
            "description": spec["description"].format(**fmt),
            "input_schema": spec["input_schema"],
            "strict": True,
        }
        for name, spec in TOOL_SCHEMAS.items()
    ]


def validate_input(name: str, payload: Any) -> str | None:
    """Return an error message, or None if the input matches the tool's schema."""
    spec = TOOL_SCHEMAS.get(name)
    if spec is None:
        return f"unknown tool {name!r}"
    try:
        jsonschema.validate(payload, spec["input_schema"])
    except jsonschema.ValidationError as e:
        where = "/".join(str(p) for p in e.absolute_path) or "input"
        return f"invalid input at {where}: {e.message}"
    return None


@dataclass
class ToolOutcome:
    content: dict[str, Any]
    is_error: bool = False

    def as_text(self, limit: int = 30_000) -> str:
        text = json.dumps(self.content, default=str, ensure_ascii=False)
        return text if len(text) <= limit else text[:limit] + '..."[truncated]"'


class ToolExecutor:
    """Runs the data tools for one run. ``submit_answer`` / ``write_plan`` are handled by the orchestrator."""

    def __init__(
        self,
        *,
        source: DataSource,
        sandbox: Sandbox,
        run: RunRecord,
        artifacts_dir: Path,
        max_rows: int,
        max_input_rows: int,
        max_points: int,
        charts_png: bool,
    ) -> None:
        self.source = source
        self.sandbox = sandbox
        self.run = run
        self.artifacts_dir = artifacts_dir
        self.max_rows = max_rows
        self.max_input_rows = max_input_rows
        self.max_points = max_points
        self.charts_png = charts_png

    def execute(self, call_id: str, name: str, payload: dict[str, Any]) -> ToolOutcome:
        start = time.perf_counter()
        handler = {
            "query_database": self._query_database,
            "run_python": self._run_python,
            "make_chart": self._make_chart,
        }.get(name)
        if handler is None:
            outcome = ToolOutcome({"error": f"unknown tool {name!r}"}, is_error=True)
        else:
            try:
                outcome = handler(call_id, payload)
            except SqlGuardError as e:
                SQL_BLOCKED.labels(reason=e.reason).inc()
                outcome = ToolOutcome({"error": f"SQL rejected by guard ({e.reason}): {e}"}, is_error=True)
            except QueryError as e:
                outcome = ToolOutcome({"error": f"query failed: {e}"}, is_error=True)
            except ChartError as e:
                outcome = ToolOutcome({"error": f"chart error: {e}"}, is_error=True)
        TOOL_CALLS.labels(tool=name, outcome="error" if outcome.is_error else "ok").inc()
        TOOL_LATENCY.labels(tool=name).observe(time.perf_counter() - start)
        return outcome

    # ----------------------------------------------------------------- handlers
    def _query_database(self, call_id: str, payload: dict[str, Any]) -> ToolOutcome:
        res = self.source.query(payload["sql"], max_rows=self.max_rows)
        return ToolOutcome(
            {
                "columns": res.columns,
                "rows": res.rows,
                "row_count": res.row_count,
                "truncated": res.truncated,
                "elapsed_ms": round(res.elapsed_ms, 1),
            }
        )

    def _run_python(self, call_id: str, payload: dict[str, Any]) -> ToolOutcome:
        frames = {}
        for item in payload["inputs"]:
            name = item["name"]
            if not name.isidentifier() or name in {"pd", "np", "stats", "result"}:
                return ToolOutcome({"error": f"input name {name!r} must be a free Python identifier"}, is_error=True)
            frames[name] = self.source.query_frame(item["sql"], max_rows=self.max_input_rows)
        res = self.sandbox.run(payload["code"], frames)
        if res.usage is not None:
            self.run.usage = self.run.usage + res.usage
        content: dict[str, Any] = {
            "ok": res.ok,
            "stdout": res.stdout,
            "result": res.result,
            "input_shapes": {k: list(v.shape) for k, v in frames.items()},
            "sandbox": self.sandbox.name,
            "duration_ms": round(res.duration_ms, 1),
        }
        if res.error:
            content["error"] = res.error
        return ToolOutcome(content, is_error=not res.ok)

    def _make_chart(self, call_id: str, payload: dict[str, Any]) -> ToolOutcome:
        res = self.source.query(payload["sql"], max_rows=self.max_points)
        if not res.rows:
            return ToolOutcome({"error": "query returned no rows to plot"}, is_error=True)
        records = res.records()
        kwargs = {
            "chart_type": payload["chart_type"],
            "title": payload["title"],
            "records": records,
            "x": payload["x"],
            "y": payload.get("y"),
            "series": payload.get("series"),
        }
        spec = build_vega_lite(**kwargs)
        chart_id = new_id("chart")
        png_path: str | None = None
        if self.charts_png:
            path = self.artifacts_dir / self.run.run_id / f"{chart_id}.png"
            if render_png(path, **kwargs):
                png_path = str(path)
        self.run.charts.append(
            Chart(
                chart_id=chart_id,
                title=payload["title"],
                chart_type=payload["chart_type"],
                vega_lite=spec,
                png_path=png_path,
                source_call_id=call_id,
            )
        )
        return ToolOutcome(
            {
                "chart_id": chart_id,
                "points": len(records),
                "truncated": res.truncated,
                "columns": res.columns,
                "preview": res.rows[:5],
                "png": png_path is not None,
            }
        )
