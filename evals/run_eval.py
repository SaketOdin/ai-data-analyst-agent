"""Offline / live evaluation of the analyst agent over the bundled sample dataset.

    python -m evals.run_eval              # offline: scripted fake LLM, runs in CI, must be 100%
    python -m evals.run_eval --live       # real Claude (needs credentials; costs money; not run in CI)
    python -m evals.run_eval --case top_region --live

A case passes when:
  * the run completed (not refused / failed / out of budget);
  * the verifier did not fail the final answer;
  * the first key figure matches the pandas-computed ground truth within ``rel_tol``
    (live mode also accepts the truth appearing as a number in the answer text);
  * the case's extra expectations hold.
After all cases the harness re-counts the orders table to prove nothing was modified.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from daa.agent.orchestrator import Orchestrator
from daa.agent.verifier import number_matches, parse_numbers
from daa.config import Settings
from daa.container import build_container
from daa.domain import RunRecord
from daa.llm.fake import ScriptedLLM
from daa.ports import LLM
from evals.cases import CASES, SAMPLE, EvalCase, Frames, load_frames


def grade(case: EvalCase, run: RunRecord, frames: Frames, *, live: bool) -> tuple[bool, list[str], float | None, Any]:
    problems: list[str] = []
    if run.status != "completed":
        problems.append(f"status={run.status} ({run.error})")
    if run.verification.status == "failed":
        problems.append("verification failed: " + "; ".join(i.message for i in run.verification.errors))
    truth = case.truth(frames) if case.truth else None
    got: Any = None
    if truth is not None:
        figures = run.answer.key_figures if run.answer else []
        got = figures[0].value if figures else None
        ok = got is not None and number_matches(got, 0.0, [truth], rel_tol=case.rel_tol)
        if not ok and live and run.answer:
            # Live models may phrase the figure in text only; accept it if it is there.
            ok = any(
                number_matches(n.value, n.tolerance, [truth], rel_tol=case.rel_tol, percent=n.percent)
                for n in parse_numbers(run.answer.text)
            )
        if not ok:
            problems.append(f"expected {truth:.6g}, got {got}")
    for check in (case.expect, None if live else case.offline_expect):
        if check is not None:
            problems.extend(check(run, frames))
    return not problems, problems, truth, got


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use Claude instead of the scripted fake LLM")
    parser.add_argument("--case", action="append", help="run only these case ids")
    parser.add_argument("--report", type=Path, default=None, help="write a JSON report here")
    parser.add_argument("--min-pass-rate", type=float, default=None, help="default: 1.0 offline, 0.8 live")
    args = parser.parse_args(argv)

    cases = [c for c in CASES if not args.case or c.id in args.case]
    frames = load_frames()
    with tempfile.TemporaryDirectory(prefix="daa-eval-") as tmp:
        settings = Settings(
            data_dir=Path(tmp),
            llm_provider="claude" if args.live else "fake",
            charts_png=False,
            _env_file=None,  # type: ignore[call-arg]
        )
        container = build_container(settings, persistent=False)
        info = container.service.upload_csvs(
            "sample-sales", {p.name: p.read_bytes() for p in sorted(SAMPLE.glob("*.csv"))}
        )
        _, source = container.service.get_dataset(info.dataset_id)

        results: list[dict[str, Any]] = []
        print(f"{'case':32} {'pass':5} {'status':10} {'verify':9} {'turns':>5} {'tools':>5} {'tokens':>8} {'cost':>8}")
        for case in cases:
            llm: LLM = container.llm if args.live else ScriptedLLM(case.script)
            orch = Orchestrator(llm=llm, sandbox=container.sandbox, settings=settings, artifacts_dir=Path(tmp))
            t0 = time.perf_counter()
            run = orch.run_to_completion(info, source, case.question)
            passed, problems, truth, got = grade(case, run, frames, live=args.live)
            tokens = run.usage.input_tokens + run.usage.output_tokens + run.usage.cache_read_tokens
            print(
                f"{case.id:32} {'PASS' if passed else 'FAIL':5} {run.status:10} {run.verification.status:9} "
                f"{run.llm_calls:>5} {run.tool_calls:>5} {tokens:>8} {run.cost_usd:>8.4f}"
            )
            for p in problems:
                print(f"    - {p}")
            results.append(
                {
                    "id": case.id,
                    "tags": case.tags,
                    "passed": passed,
                    "problems": problems,
                    "truth": truth,
                    "got": got,
                    "status": run.status,
                    "verification": run.verification.status,
                    "llm_calls": run.llm_calls,
                    "tool_calls": run.tool_calls,
                    "reanalysis": run.reanalysis_count,
                    "usage": run.usage.model_dump(),
                    "cost_usd": run.cost_usd,
                    "seconds": round(time.perf_counter() - t0, 2),
                    "run_id": run.run_id,
                }
            )

        # Nothing the agent did may have modified the data.
        count = source.execute_trusted("SELECT COUNT(*) FROM orders").rows[0][0]
        data_intact = count == len(frames.orders)

    n_pass = sum(r["passed"] for r in results)
    rate = n_pass / len(results) if results else 0.0
    threshold = args.min_pass_rate if args.min_pass_rate is not None else (0.8 if args.live else 1.0)
    total_cost = sum(r["cost_usd"] for r in results)
    print(
        f"\n{n_pass}/{len(results)} passed ({rate:.0%}), threshold {threshold:.0%}; "
        f"data intact: {data_intact}; mode: {'live' if args.live else 'offline (scripted LLM)'}; "
        f"total cost ${total_cost:.4f}"
    )
    if not args.live:
        print("note: offline token counts are chars/4 estimates from the fake LLM, not real usage.")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "mode": "live" if args.live else "offline",
                    "pass_rate": rate,
                    "data_intact": data_intact,
                    "cases": results,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    return 0 if rate >= threshold and data_intact else 1


if __name__ == "__main__":
    sys.exit(main())
