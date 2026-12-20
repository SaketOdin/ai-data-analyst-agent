"""Domain model: datasets, query results, runs, steps, answers and verification.

Everything persisted (the run record) is a pydantic model so it serialises to JSON
for the run store and the API without a separate DTO layer.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- data


class ColumnProfile(BaseModel):
    name: str
    type: str
    null_fraction: float = 0.0
    distinct: int | None = None
    min: Any = None
    max: Any = None
    top_values: list[Any] = Field(default_factory=list)


class TableProfile(BaseModel):
    name: str
    row_count: int
    columns: list[ColumnProfile]
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class DatasetInfo(BaseModel):
    dataset_id: str
    name: str
    kind: Literal["duckdb", "sqlite", "postgres"]
    tables: list[TableProfile] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]


class QueryResult(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool = False
    elapsed_ms: float = 0.0

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def records(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, r, strict=False)) for r in self.rows]


# --------------------------------------------------------------------------- tokens


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


# --------------------------------------------------------------------------- runs

StepKind = Literal["plan", "llm", "tool", "verify", "note"]
RunStatus = Literal["running", "completed", "refused", "budget_exhausted", "failed"]


class Step(BaseModel):
    index: int
    kind: StepKind
    name: str = ""
    tool_call_id: str | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False
    duration_ms: float = 0.0
    usage: Usage | None = None
    at: datetime = Field(default_factory=utcnow)


class KeyFigure(BaseModel):
    label: str
    value: float
    unit: str = ""
    source_call_id: str
    check_sql: str | None = None


class Answer(BaseModel):
    text: str
    key_figures: list[KeyFigure] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    figure: str | None = None


class VerificationReport(BaseModel):
    status: Literal["passed", "warnings", "failed", "unverified"] = "unverified"
    issues: list[VerificationIssue] = Field(default_factory=list)
    checks_run: int = 0

    @property
    def errors(self) -> list[VerificationIssue]:
        return [i for i in self.issues if i.severity == "error"]


class Chart(BaseModel):
    chart_id: str
    title: str
    chart_type: str
    vega_lite: dict[str, Any]
    png_path: str | None = None
    source_call_id: str


class RunRecord(BaseModel):
    run_id: str = Field(default_factory=lambda: new_id("run"))
    dataset_id: str
    question: str
    status: RunStatus = "running"
    model: str = ""
    plan: list[str] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    answer: Answer | None = None
    verification: VerificationReport = Field(default_factory=VerificationReport)
    charts: list[Chart] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0
    reanalysis_count: int = 0
    error: str | None = None
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None

    def add_step(self, kind: StepKind, **kw: Any) -> Step:
        step = Step(index=len(self.steps), kind=kind, **kw)
        self.steps.append(step)
        return step

    def tool_step(self, call_id: str) -> Step | None:
        for s in self.steps:
            if s.kind == "tool" and s.tool_call_id == call_id:
                return s
        return None


class RunEvent(BaseModel):
    """One item of the SSE stream emitted while a run progresses."""

    type: Literal["run_started", "plan", "llm_turn", "tool_call", "tool_result", "verification", "final", "error"]
    run_id: str
    data: dict[str, Any] = Field(default_factory=dict)
