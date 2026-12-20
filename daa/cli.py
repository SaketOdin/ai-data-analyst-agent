"""Command-line interface.

daa sample                                  # ingest the bundled sample dataset
daa ingest sales data/orders.csv data/customers.csv
daa connect-sqlite mydb ./data/my.sqlite
daa datasets
daa ask ds_123 "Which region grew fastest in Q4?"
daa run run_456                             # full stored trace as JSON
daa serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from daa.config import get_settings
from daa.container import build_container
from daa.domain import RunEvent
from daa.observability import configure_logging
from daa.services import InvalidRequestError, NotFoundError


def _sample_dir() -> Path:
    """Repo checkout (editable install) first, then the working directory (Docker image)."""
    for candidate in (Path(__file__).resolve().parent.parent / "data" / "sample", Path.cwd() / "data" / "sample"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("bundled sample data (data/sample) not found")


def _print_event(event: RunEvent) -> None:
    d = event.data
    if event.type == "plan":
        print("plan:", *(f"  {i}. {s}" for i, s in enumerate(d["steps"], 1)), sep="\n", file=sys.stderr)
    elif event.type == "tool_call":
        body = d["input"].get("sql") or d["input"].get("code") or json.dumps(d["input"])
        print(f"-> {d['name']} [{d['id']}]\n   {body}", file=sys.stderr)
    elif event.type == "tool_result":
        status = "ERROR" if d["is_error"] else "ok"
        print(f"<- {d['name']} {status}: {json.dumps(d['output'], default=str)[:300]}", file=sys.stderr)
    elif event.type == "verification":
        print(f"verification: {d['status']} {[i['message'] for i in d['issues']]}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="daa", description="AI data analyst agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample", help="ingest the bundled sample dataset")
    p_ing = sub.add_parser("ingest", help="ingest CSV files as a new dataset")
    p_ing.add_argument("name")
    p_ing.add_argument("files", nargs="+", type=Path)
    p_sql = sub.add_parser("connect-sqlite", help="register a SQLite database (read-only)")
    p_sql.add_argument("name")
    p_sql.add_argument("path")
    sub.add_parser("datasets", help="list datasets")
    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("dataset_id")
    p_ask.add_argument("question")
    p_ask.add_argument("--json", action="store_true", help="print the full run record")
    p_run = sub.add_parser("run", help="show a stored run")
    p_run.add_argument("run_id")
    p_srv = sub.add_parser("serve", help="start the HTTP API")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("daa.main:create_app", factory=True, host=args.host, port=args.port)
        return 0

    settings = get_settings()
    configure_logging(settings.env, stream=sys.stderr)
    container = build_container(settings)
    service = container.service
    try:
        if args.cmd in ("sample", "ingest"):
            files = sorted(_sample_dir().glob("*.csv")) if args.cmd == "sample" else args.files
            name = "sample-sales" if args.cmd == "sample" else args.name
            info = service.upload_csvs(name, {f.name: f.read_bytes() for f in files})
            print(info.dataset_id)
            for t in info.tables:
                print(f"  {t.name}: {t.row_count} rows, {len(t.columns)} columns", file=sys.stderr)
        elif args.cmd == "connect-sqlite":
            print(service.connect_sqlite(args.name, args.path).dataset_id)
        elif args.cmd == "datasets":
            for d in container.catalog.list():
                print(f"{d.dataset_id}\t{d.kind}\t{d.name}\t{', '.join(d.table_names())}")
        elif args.cmd == "ask":
            final = None
            for event in service.ask_stream(args.dataset_id, args.question):
                _print_event(event)
                if event.type == "final":
                    final = event.data
            assert final is not None
            if args.json:
                print(json.dumps(final, indent=2, default=str))
            else:
                answer = final.get("answer") or {}
                print("\n" + (answer.get("text") or f"[{final['status']}] {final.get('error')}"))
                print(
                    f"\nstatus={final['status']} verification={final['verification']['status']} "
                    f"llm_calls={final['llm_calls']} tool_calls={final['tool_calls']} "
                    f"cost=${final['cost_usd']:.4f} run={final['run_id']}",
                    file=sys.stderr,
                )
        elif args.cmd == "run":
            print(service.get_run(args.run_id).model_dump_json(indent=2))
    except (InvalidRequestError, NotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
