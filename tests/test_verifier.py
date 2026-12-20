from __future__ import annotations

import pytest

from daa.agent.verifier import Verifier, collect_numbers, number_matches, parse_numbers
from daa.data.duckdb_source import DuckDBSource
from daa.domain import Answer, KeyFigure, RunRecord


def _run_with_query(duck: DuckDBSource, sql: str, call_id: str = "c1") -> RunRecord:
    run = RunRecord(dataset_id="d", question="q")
    res = duck.query(sql, max_rows=50)
    run.add_step(
        "tool",
        name="query_database",
        tool_call_id=call_id,
        input={"sql": sql},
        output={"columns": res.columns, "rows": res.rows, "row_count": res.row_count},
    )
    return run


def test_parse_numbers_handles_formats() -> None:
    nums = {n.text: n for n in parse_numbers("Revenue $1,234,567.89 grew 12.5% to 3.2M on 2025-10-01 (n=2,400).")}
    assert nums["$1,234,567.89"].value == pytest.approx(1234567.89)
    assert nums["12.5%"].percent
    assert nums["3.2M"].value == pytest.approx(3.2e6) and nums["3.2M"].tolerance == pytest.approx(0.05e6)
    assert "2,400" in nums
    assert not any("2025" in t for t in nums)  # ISO dates are not claims


def test_number_matches_respects_display_rounding() -> None:
    assert number_matches(1234.6, 0.05, [1234.5678], rel_tol=0.0)
    assert not number_matches(1235.0, 0.05, [1234.5678], rel_tol=0.0)
    assert number_matches(12.5, 0.05, [0.12512], rel_tol=0.0, percent=True)
    assert number_matches(100.4, 0.0, [100.0], rel_tol=0.005)


def test_collect_numbers_skips_timing_fields() -> None:
    nums = list(collect_numbers({"rows": [[1, "a", 2.5]], "elapsed_ms": 99.0, "stdout": "mean = 7.25"}))
    assert nums == [1.0, 2.5, 7.25]


def test_passes_when_figure_traceable_and_independently_rederived(duck: DuckDBSource) -> None:
    run = _run_with_query(duck, "SELECT ROUND(SUM(revenue), 2) AS total FROM orders")
    total = run.steps[0].output["rows"][0][0]
    answer = Answer(
        text=f"Total revenue was ${total:,.2f}.",
        key_figures=[
            KeyFigure(
                label="total",
                value=total,
                source_call_id="c1",
                check_sql="SELECT SUM(units * unit_price * (1 - discount)) FROM orders",
            )
        ],
    )
    report = Verifier(duck).verify(answer, run)
    assert report.status == "passed", report.issues
    assert report.checks_run == 2
    assert any(s.kind == "verify" and s.name == "check_sql" for s in run.steps)


def test_flags_value_missing_from_cited_source(duck: DuckDBSource) -> None:
    run = _run_with_query(duck, "SELECT COUNT(*) AS n FROM orders")
    answer = Answer(
        text="There are 9,999 orders.",
        key_figures=[KeyFigure(label="n", value=9999, source_call_id="c1", check_sql=None)],
    )
    report = Verifier(duck).verify(answer, run)
    assert report.status == "failed"
    codes = {i.code for i in report.issues}
    assert {"value_not_in_source", "no_independent_check", "untraceable_number"} <= codes


def test_flags_unknown_source(duck: DuckDBSource) -> None:
    run = _run_with_query(duck, "SELECT COUNT(*) AS n FROM orders")
    answer = Answer(text="2,400", key_figures=[KeyFigure(label="n", value=2400, source_call_id="nope")])
    assert "unknown_source" in {i.code for i in Verifier(duck).verify(answer, run).issues}


def test_detects_mismatch_against_independent_check(duck: DuckDBSource) -> None:
    run = _run_with_query(duck, "SELECT COUNT(*) AS n FROM orders WHERE region = 'West'")
    west = run.steps[0].output["rows"][0][0]
    answer = Answer(
        text=f"{west} West orders",
        key_figures=[
            KeyFigure(label="west", value=west, source_call_id="c1", check_sql="SELECT COUNT(*) FROM orders")
        ],  # wrong check: all regions
    )
    report = Verifier(duck).verify(answer, run)
    assert report.status == "failed"
    assert [i.code for i in report.errors] == ["check_mismatch"]


def test_rejects_check_that_repeats_the_source_query(duck: DuckDBSource) -> None:
    run = _run_with_query(duck, "SELECT COUNT(*) AS n FROM orders")
    answer = Answer(
        text="2,400 orders",
        key_figures=[
            KeyFigure(label="n", value=2400, source_call_id="c1", check_sql="select   count(*) as n from orders")
        ],
    )
    assert "check_not_independent" in {i.code for i in Verifier(duck).verify(answer, run).errors}


def test_check_sql_goes_through_the_guard(duck: DuckDBSource) -> None:
    run = _run_with_query(duck, "SELECT COUNT(*) AS n FROM orders")
    answer = Answer(
        text="2,400 orders",
        key_figures=[KeyFigure(label="n", value=2400, source_call_id="c1", check_sql="DELETE FROM orders")],
    )
    assert "check_failed" in {i.code for i in Verifier(duck).verify(answer, run).errors}


def test_percent_figures_match_fraction_sources(duck: DuckDBSource) -> None:
    run = _run_with_query(duck, "SELECT AVG(CASE WHEN discount > 0 THEN 1.0 ELSE 0 END) AS frac FROM orders")
    frac = run.steps[0].output["rows"][0][0]
    pct = round(frac * 100, 1)
    answer = Answer(
        text=f"{pct}% of orders were discounted.",
        key_figures=[
            KeyFigure(
                label="pct",
                value=pct,
                unit="%",
                source_call_id="c1",
                check_sql="SELECT 100.0 * COUNT(*) FILTER (WHERE discount > 0) / COUNT(*) FROM orders",
            )
        ],
    )
    assert Verifier(duck).verify(answer, run).status == "passed"


def test_small_counts_and_years_are_not_flagged(duck: DuckDBSource) -> None:
    run = _run_with_query(duck, "SELECT COUNT(*) AS n FROM orders")
    answer = Answer(
        text="Across the 4 regions in 2025 there were 2,400 orders.",
        key_figures=[KeyFigure(label="n", value=2400, source_call_id="c1", check_sql="SELECT SUM(1) FROM orders")],
    )
    assert Verifier(duck).verify(answer, run).status == "passed"
