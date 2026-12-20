from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from daa.agent.tools import TOOL_SCHEMAS, ToolExecutor, tool_definitions, validate_input
from daa.charts import ChartError, build_vega_lite, render_png
from daa.data.duckdb_source import DuckDBSource
from daa.domain import RunRecord
from tests.test_orchestrator import InstantSandbox


def _walk_objects(schema: dict[str, Any]) -> list[dict[str, Any]]:
    found = []
    if schema.get("type") == "object":
        found.append(schema)
        for prop in schema.get("properties", {}).values():
            found.extend(_walk_objects(prop))
    if schema.get("type") == "array":
        found.extend(_walk_objects(schema["items"]))
    return found


def test_tool_definitions_are_strict_compatible() -> None:
    tools = tool_definitions(max_rows=200, max_input_rows=1000, max_points=500, imports=frozenset({"pandas"}))
    assert [t["name"] for t in tools] == list(TOOL_SCHEMAS)
    for tool in tools:
        assert tool["strict"] is True
        assert "{" not in tool["description"]  # all placeholders filled
        for obj in _walk_objects(tool["input_schema"]):
            # Strict mode: closed objects and every property required.
            assert obj["additionalProperties"] is False
            assert sorted(obj["required"]) == sorted(obj["properties"])


def test_tool_definitions_are_deterministic_for_prompt_caching() -> None:
    kw: dict[str, Any] = {"max_rows": 200, "max_input_rows": 1000, "max_points": 500, "imports": frozenset({"b", "a"})}
    assert tool_definitions(**kw) == tool_definitions(**kw)


def test_validate_input() -> None:
    assert validate_input("query_database", {"purpose": "x", "sql": "SELECT 1"}) is None
    assert "purpose" in (validate_input("query_database", {"sql": "SELECT 1"}) or "")
    assert "additional" in (validate_input("query_database", {"purpose": "x", "sql": "s", "x": 1}) or "").lower()
    assert "unknown tool" in (validate_input("rm_rf", {}) or "")
    bad_chart = {"purpose": "p", "title": "t", "chart_type": "pie", "sql": "s", "x": "a", "y": None, "series": None}
    assert validate_input("make_chart", bad_chart) is not None


def test_vega_lite_spec_for_bar_and_line() -> None:
    rows = [{"region": "West", "revenue": 10.0}, {"region": "East", "revenue": 5.0}]
    spec = build_vega_lite(chart_type="bar", title="Rev", records=rows, x="region", y="revenue", series=None)
    assert spec["$schema"].endswith("vega-lite/v5.json")
    assert spec["mark"] == "bar" and spec["data"]["values"] == rows
    assert spec["encoding"]["x"]["type"] == "nominal" and spec["encoding"]["y"]["type"] == "quantitative"

    ts = [{"d": "2025-01-01", "v": 1}, {"d": "2025-02-01", "v": 2}]
    line = build_vega_lite(chart_type="line", title="T", records=ts, x="d", y="v", series=None)
    assert line["encoding"]["x"]["type"] == "temporal"


def test_chart_validation_errors() -> None:
    rows = [{"a": 1, "b": 2}]
    with pytest.raises(ChartError, match="not in the query result"):
        build_vega_lite(chart_type="bar", title="t", records=rows, x="a", y="zzz", series=None)
    with pytest.raises(ChartError, match="need a y"):
        build_vega_lite(chart_type="scatter", title="t", records=rows, x="a", y=None, series=None)


def test_png_rendering(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    path = tmp_path / "c.png"
    rows = [{"m": i, "v": i * 2.0, "s": "a" if i % 2 else "b"} for i in range(1, 13)]
    assert render_png(path, chart_type="line", title="t", records=rows, x="m", y="v", series="s")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_make_chart_tool_records_chart_on_run(duck: DuckDBSource, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    run = RunRecord(dataset_id="d", question="q")
    ex = ToolExecutor(
        source=duck,
        sandbox=InstantSandbox(),
        run=run,
        artifacts_dir=tmp_path,
        max_rows=50,
        max_input_rows=1000,
        max_points=100,
        charts_png=True,
    )
    out = ex.execute(
        "c1",
        "make_chart",
        {
            "purpose": "p",
            "title": "Revenue by region",
            "chart_type": "bar",
            "sql": "SELECT region, SUM(revenue) AS revenue FROM orders GROUP BY 1",
            "x": "region",
            "y": "revenue",
            "series": None,
        },
    )
    assert not out.is_error and out.content["points"] == 4 and out.content["png"]
    assert len(run.charts) == 1 and run.charts[0].source_call_id == "c1"
    assert Path(run.charts[0].png_path or "").is_file()

    bad = ex.execute(
        "c2",
        "make_chart",
        {
            "purpose": "p",
            "title": "t",
            "chart_type": "bar",
            "sql": "SELECT region FROM orders GROUP BY 1",
            "x": "region",
            "y": "nope",
            "series": None,
        },
    )
    assert bad.is_error and "chart error" in bad.content["error"]
