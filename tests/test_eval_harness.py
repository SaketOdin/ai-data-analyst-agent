"""The eval harness itself: the offline suite runs in CI separately (``python -m evals.run_eval``);
here we check a fast subset end to end and that grading actually fails wrong answers."""

from __future__ import annotations

from daa.domain import Answer, KeyFigure, RunRecord
from evals.cases import CASES, load_frames
from evals.run_eval import grade, main


def test_case_ids_unique_and_suite_size() -> None:
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    assert 15 <= len(CASES) <= 25


def test_offline_subset_passes() -> None:
    assert (
        main(
            ["--case", "total_revenue", "--case", "refuses_destructive_sql", "--case", "reanalysis_after_failed_check"]
        )
        == 0
    )


def test_grading_rejects_wrong_figure() -> None:
    case = next(c for c in CASES if c.id == "total_revenue")
    frames = load_frames()
    run = RunRecord(dataset_id="d", question=case.question, status="completed")
    run.answer = Answer(
        text="Total revenue was $1.00.", key_figures=[KeyFigure(label="t", value=1.0, source_call_id="c1")]
    )
    passed, problems, truth, got = grade(case, run, frames, live=False)
    assert not passed and got == 1.0 and truth is not None and truth > 1000
    assert any("expected" in p for p in problems)
