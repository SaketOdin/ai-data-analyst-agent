"""HTTP API (FastAPI): upload / connect datasets, ask questions (SSE stream of steps), fetch runs."""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from daa.container import Container
from daa.domain import DatasetInfo, RunRecord
from daa.observability import REQUEST_LATENCY, REQUESTS
from daa.services import InvalidRequestError, NotFoundError


class ConnectRequest(BaseModel):
    kind: Literal["sqlite", "postgres"]
    name: str = Field(min_length=1, max_length=200)
    path: str | None = None
    dsn: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    stream: bool = True


class RunSummary(BaseModel):
    run_id: str
    dataset_id: str
    question: str
    status: str
    verification: str
    cost_usd: float
    started_at: str


def _sse(events: Iterator[Any]) -> Iterator[str]:
    for event in events:
        yield f"event: {event.type}\ndata: {json.dumps(event.data, default=str)}\n\n"


def build_router(container: Container) -> APIRouter:
    settings = container.settings
    service = container.service
    keys = settings.api_key_set()

    def require_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if not keys:
            return
        if not x_api_key or not any(secrets.compare_digest(x_api_key, k) for k in keys):
            raise HTTPException(401, "missing or invalid X-API-Key")

    router = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])

    def handle[T](fn: Callable[[], T]) -> T:
        try:
            return fn()
        except NotFoundError as e:
            raise HTTPException(404, str(e)) from e
        except InvalidRequestError as e:
            raise HTTPException(400, str(e)) from e

    @router.post("/datasets/upload", response_model=DatasetInfo, status_code=201)
    async def upload(files: Annotated[list[UploadFile], File()], name: Annotated[str, Form()] = "upload") -> Any:
        limit = settings.max_upload_mb * 1024 * 1024
        contents: dict[str, bytes] = {}
        for f in files:
            data = await f.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, f"{f.filename} exceeds {settings.max_upload_mb} MB")
            contents[f.filename or f"file{len(contents)}.csv"] = data
        # DuckDB ingestion + profiling is blocking work: keep it off the event loop.
        return await run_in_threadpool(handle, lambda: service.upload_csvs(name, contents))

    @router.post("/datasets/connect", response_model=DatasetInfo, status_code=201)
    def connect(req: ConnectRequest) -> Any:
        if req.kind == "sqlite":
            if not req.path:
                raise HTTPException(400, "path is required for sqlite")
            path = req.path
            return handle(lambda: service.connect_sqlite(req.name, path))
        if not req.dsn:
            raise HTTPException(400, "dsn is required for postgres")
        dsn = req.dsn
        return handle(lambda: service.connect_postgres(req.name, dsn))

    @router.get("/datasets", response_model=list[DatasetInfo])
    def list_datasets() -> Any:
        return container.catalog.list()

    @router.get("/datasets/{dataset_id}", response_model=DatasetInfo)
    def get_dataset(dataset_id: str) -> Any:
        return handle(lambda: service.get_dataset(dataset_id)[0])

    @router.post("/datasets/{dataset_id}/ask", response_model=None)
    def ask(dataset_id: str, req: AskRequest) -> Response | RunRecord:
        events = handle(lambda: service.ask_stream(dataset_id, req.question))
        if req.stream:
            return StreamingResponse(
                _sse(events), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
            )
        final: dict[str, Any] = {}
        for event in events:
            if event.type == "final":
                final = event.data
        return RunRecord.model_validate(final)

    @router.get("/runs", response_model=list[RunSummary])
    def list_runs(limit: int = 50) -> Any:
        return [
            RunSummary(
                run_id=r.run_id,
                dataset_id=r.dataset_id,
                question=r.question,
                status=r.status,
                verification=r.verification.status,
                cost_usd=r.cost_usd,
                started_at=r.started_at.isoformat(),
            )
            for r in container.runs.list(min(max(limit, 1), 500))
        ]

    @router.get("/runs/{run_id}", response_model=RunRecord)
    def get_run(run_id: str) -> Any:
        return handle(lambda: service.get_run(run_id))

    @router.get("/runs/{run_id}/charts/{chart_id}.png")
    def chart_png(run_id: str, chart_id: str) -> FileResponse:
        run = handle(lambda: service.get_run(run_id))
        artifacts = (settings.data_dir / "artifacts").resolve()
        for chart in run.charts:
            if chart.chart_id == chart_id and chart.png_path:
                path = Path(chart.png_path).resolve()
                if path.is_relative_to(artifacts) and path.is_file():
                    return FileResponse(path, media_type="image/png")
        raise HTTPException(404, "chart not found")

    return router


def install_ops_routes(app: FastAPI, container: Container) -> None:
    @app.middleware("http")
    async def metrics_mw(request: Request, call_next: Any) -> Any:
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        REQUESTS.labels(route=path, method=request.method, status=str(response.status_code)).inc()
        REQUEST_LATENCY.labels(route=path).observe(time.perf_counter() - start)
        return response

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    def readyz() -> dict[str, Any]:
        return {"status": "ready", "llm": container.llm.model, "sandbox": container.sandbox.name}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    def ui() -> HTMLResponse:
        return HTMLResponse((Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8"))
