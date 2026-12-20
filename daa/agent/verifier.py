"""Interpret-and-check step: deterministic verification of the agent's answer.

The model writes the narrative; this module checks the numbers. For every key
figure in ``submit_answer``:

1. **Traceability** - the figure must appear (allowing for display rounding) in the
   output of the tool call it cites (``source_call_id``).
2. **Independent re-derivation** - ``check_sql`` must be a *different* query from
   the one that produced the figure; it is run through the same SQL guard and its
   first numeric value must match the figure.

Every other number in the answer text is also looked for in the tool outputs;
numbers that cannot be traced are reported as warnings ("possible hallucination").

Errors send the agent back to re-analyze (bounded by ``agent_max_reanalysis``);
warnings are attached to the final answer.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

from daa.data.sql_guard import SqlGuardError, normalize_sql
from daa.domain import Answer, RunRecord, VerificationIssue, VerificationReport
from daa.ports import DataSource, QueryError

_ISO_DATE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?(?:[T ][\d:.]+)?\b")
_NUMBER = re.compile(
    r"(?<![\w.])(?P<sign>[-+−])?\$?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<suffix>\s?%|\s?(?:k|K|M|B|bn|million|billion|thousand)\b)?"
)
_MULTIPLIERS = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "B": 1e9, "bn": 1e9, "billion": 1e9}


@dataclass(frozen=True)
class DisplayedNumber:
    """A number as written: value plus how precisely it was written."""

    value: float
    tolerance: float  # half a unit of the last displayed digit, after the multiplier
    percent: bool
    text: str


def parse_numbers(text: str) -> list[DisplayedNumber]:
    out: list[DisplayedNumber] = []
    for m in _NUMBER.finditer(_ISO_DATE.sub(" ", text)):
        raw = m.group("num")
        decimals = len(raw.split(".", 1)[1]) if "." in raw else 0
        value = float(raw.replace(",", ""))
        suffix = (m.group("suffix") or "").strip()
        mult = _MULTIPLIERS.get(suffix, 1.0)
        if m.group("sign") in ("-", "−"):
            value = -value
        out.append(
            DisplayedNumber(
                value=value * mult,
                tolerance=0.5 * 10 ** (-decimals) * mult,
                percent=suffix == "%",
                text=m.group(0).strip(),
            )
        )
    return out


def _is_trivial(n: DisplayedNumber) -> bool:
    """Small counts ("top 3"), list markers and bare years are not claims worth tracing."""
    if n.percent:
        return False
    v = abs(n.value)
    is_int = float(v).is_integer() and n.tolerance >= 0.5
    return is_int and (v <= 10 or (1900 <= v <= 2100 and "," not in n.text))


def collect_numbers(payload: Any) -> Iterator[float]:
    """Every numeric value in a tool output (JSON values, plus numbers printed to stdout)."""
    if isinstance(payload, bool) or payload is None:
        return
    if isinstance(payload, int | float):
        if not (isinstance(payload, float) and (math.isnan(payload) or math.isinf(payload))):
            yield float(payload)
        return
    if isinstance(payload, str):
        for n in parse_numbers(payload):
            yield n.value
        return
    if isinstance(payload, dict):
        for k, v in payload.items():
            if k in ("elapsed_ms", "duration_ms", "row_count"):
                continue
            yield from collect_numbers(v)
        return
    if isinstance(payload, list | tuple):
        for v in payload:
            yield from collect_numbers(v)


def number_matches(
    value: float, tolerance: float, candidates: Iterable[float], *, rel_tol: float, percent: bool = False
) -> bool:
    scales = (1.0, 100.0, 0.01) if percent else (1.0,)
    for c in candidates:
        for s in scales:
            x = c * s
            if abs(x - value) <= tolerance + 1e-9 or abs(x - value) <= rel_tol * max(abs(x), 1e-12):
                return True
    return False


def _figure_tolerance(value: float) -> float:
    """Display tolerance for a JSON number: infer decimals from its shortest repr."""
    text = repr(float(value))
    if "e" in text or "E" in text:
        return 0.0
    decimals = len(text.split(".", 1)[1].rstrip("0")) if "." in text else 0
    return 0.5 * 10 ** (-decimals) if decimals <= 6 else 0.0


def _first_number(rows: list[list[Any]]) -> float | None:
    for row in rows[:1]:
        for v in row:
            if isinstance(v, int | float) and not isinstance(v, bool):
                return float(v)
    return None


class Verifier:
    def __init__(self, source: DataSource, *, rel_tol: float = 0.005) -> None:
        self.source = source
        self.rel_tol = rel_tol

    def verify(self, answer: Answer, run: RunRecord) -> VerificationReport:
        issues: list[VerificationIssue] = []
        checks = 0
        all_numbers: list[float] = []
        for step in run.steps:
            if step.kind == "tool" and not step.is_error:
                all_numbers.extend(collect_numbers(step.output))

        if not answer.key_figures:
            issues.append(
                VerificationIssue(
                    severity="warning", code="no_key_figures", message="answer has no key figures to verify"
                )
            )

        for fig in answer.key_figures:
            percent = "%" in fig.unit or "percent" in fig.unit.lower()
            tol = _figure_tolerance(fig.value)
            src = run.tool_step(fig.source_call_id)
            checks += 1
            if src is None or src.is_error:
                issues.append(
                    VerificationIssue(
                        severity="error",
                        code="unknown_source",
                        figure=fig.label,
                        message=f"source_call_id {fig.source_call_id!r} is not a successful tool call in this run",
                    )
                )
            elif not number_matches(fig.value, tol, collect_numbers(src.output), rel_tol=self.rel_tol, percent=percent):
                issues.append(
                    VerificationIssue(
                        severity="error",
                        code="value_not_in_source",
                        figure=fig.label,
                        message=f"{fig.value} does not appear in the output of {fig.source_call_id}",
                    )
                )

            if not fig.check_sql:
                issues.append(
                    VerificationIssue(
                        severity="warning",
                        code="no_independent_check",
                        figure=fig.label,
                        message="no check_sql given; figure was not independently re-derived",
                    )
                )
                continue
            checks += 1
            if src is not None and src.name == "query_database":
                original = str(src.input.get("sql", ""))
                if normalize_sql(original, self.source.dialect) == normalize_sql(fig.check_sql, self.source.dialect):
                    issues.append(
                        VerificationIssue(
                            severity="error",
                            code="check_not_independent",
                            figure=fig.label,
                            message="check_sql is the same query as the source; re-derive it a different way",
                        )
                    )
                    continue
            try:
                res = self.source.query(fig.check_sql, max_rows=5)
            except (SqlGuardError, QueryError) as e:
                issues.append(
                    VerificationIssue(
                        severity="error", code="check_failed", figure=fig.label, message=f"check_sql failed: {e}"
                    )
                )
                continue
            check_value = _first_number(res.rows)
            run.add_step(
                "verify",
                name="check_sql",
                input={"figure": fig.label, "sql": fig.check_sql},
                output={"columns": res.columns, "rows": res.rows, "check_value": check_value, "claimed": fig.value},
            )
            if check_value is None:
                issues.append(
                    VerificationIssue(
                        severity="error",
                        code="check_failed",
                        figure=fig.label,
                        message="check_sql returned no numeric value",
                    )
                )
            elif not number_matches(fig.value, tol, [check_value], rel_tol=self.rel_tol, percent=percent):
                issues.append(
                    VerificationIssue(
                        severity="error",
                        code="check_mismatch",
                        figure=fig.label,
                        message=f"claimed {fig.value} but independent check returned {check_value}",
                    )
                )
            else:
                all_numbers.append(check_value)

        # Every number in the narrative should be traceable to some tool output.
        untraceable = [
            n.text
            for n in parse_numbers(answer.text)
            if not _is_trivial(n)
            and not number_matches(n.value, n.tolerance, all_numbers, rel_tol=self.rel_tol, percent=n.percent)
        ]
        if untraceable:
            issues.append(
                VerificationIssue(
                    severity="warning",
                    code="untraceable_number",
                    message="numbers in the answer not found in any tool output: " + ", ".join(untraceable[:10]),
                )
            )

        status: Literal["passed", "warnings", "failed"]
        if any(i.severity == "error" for i in issues):
            status = "failed"
        elif issues:
            status = "warnings"
        else:
            status = "passed"
        return VerificationReport(status=status, issues=issues, checks_run=checks)
