from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from daa.container import build_container
from daa.main import create_app
from tests.conftest import SAMPLE, make_settings
from tests.test_orchestrator import InstantSandbox


def _client(tmp_path: Path, **overrides: Any) -> TestClient:
    settings = make_settings(tmp_path, allowed_db_dirs=str(tmp_path / "dbs"), **overrides)
    container = build_container(settings, sandbox=InstantSandbox())  # DemoLLM: offline, deterministic
    return TestClient(create_app(settings, container))


def _upload(client: TestClient, **headers: str) -> dict[str, Any]:
    files = [("files", (p.name, p.read_bytes(), "text/csv")) for p in sorted(SAMPLE.glob("*.csv"))]
    r = client.post("/v1/datasets/upload", files=files, data={"name": "sales"}, headers=headers)
    assert r.status_code == 201, r.text
    body: dict[str, Any] = r.json()
    return body


def _sse_events(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for chunk in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in chunk.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_upload_ask_stream_and_fetch_run(tmp_path: Path) -> None:
    client = _client(tmp_path)
    ds = _upload(client)
    assert {t["name"] for t in ds["tables"]} == {"customers", "orders"}

    r = client.post(f"/v1/datasets/{ds['dataset_id']}/ask", json={"question": "How big is the data?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(r.text)
    types = [t for t, _ in events]
    assert types[0] == "run_started" and types[-1] == "final"
    assert {"plan", "tool_call", "tool_result", "verification"} <= set(types)
    final = events[-1][1]
    assert final["status"] == "completed" and final["verification"]["status"] == "passed"

    stored = client.get(f"/v1/runs/{final['run_id']}")
    assert stored.status_code == 200
    run = stored.json()
    assert run["question"] == "How big is the data?" and len(run["steps"]) >= 4
    assert client.get("/v1/runs").json()[0]["run_id"] == final["run_id"]


def test_ask_non_streaming_returns_run_record(tmp_path: Path) -> None:
    client = _client(tmp_path)
    ds = _upload(client)
    r = client.post(f"/v1/datasets/{ds['dataset_id']}/ask", json={"question": "rows?", "stream": False})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"]["key_figures"][0]["value"] == 300  # first table: customers


def test_errors_map_to_http_status(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.post("/v1/datasets/ds_missing/ask", json={"question": "x"}).status_code == 404
    assert client.get("/v1/runs/run_missing").status_code == 404
    bad = client.post("/v1/datasets/upload", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert bad.status_code == 400
    ds = _upload(client)
    assert client.post(f"/v1/datasets/{ds['dataset_id']}/ask", json={"question": ""}).status_code == 422


def test_connect_sqlite_restricted_to_allowed_dirs(tmp_path: Path, sqlite_db: Path) -> None:
    client = _client(tmp_path)
    outside = client.post("/v1/datasets/connect", json={"kind": "sqlite", "name": "x", "path": str(sqlite_db)})
    assert outside.status_code == 400 and "outside" in outside.json()["detail"]

    allowed = tmp_path / "dbs"
    allowed.mkdir()
    target = allowed / "shop.sqlite"
    target.write_bytes(sqlite_db.read_bytes())
    ok = client.post("/v1/datasets/connect", json={"kind": "sqlite", "name": "shop", "path": str(target)})
    assert ok.status_code == 201 and ok.json()["tables"][0]["name"] == "products"

    pg = client.post("/v1/datasets/connect", json={"kind": "postgres", "name": "pg", "dsn": "postgresql://x"})
    assert pg.status_code == 400 and "disabled" in pg.json()["detail"]


def test_api_key_auth(tmp_path: Path) -> None:
    client = _client(tmp_path, api_keys="k1,k2")
    assert client.get("/v1/datasets").status_code == 401
    assert client.get("/v1/datasets", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/v1/datasets", headers={"X-API-Key": "k2"}).status_code == 200
    assert client.get("/healthz").status_code == 200  # ops endpoints stay open for probes


def test_ops_endpoints(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/readyz").json()["llm"] == "fake-demo"
    client.get("/v1/datasets")
    metrics = client.get("/metrics").text
    assert "daa_http_requests_total" in metrics
    assert "AI Data Analyst Agent" in client.get("/").text


def test_catalog_and_runs_persist_across_restarts(tmp_path: Path) -> None:
    client = _client(tmp_path)
    ds = _upload(client)
    r = client.post(f"/v1/datasets/{ds['dataset_id']}/ask", json={"question": "q", "stream": False})
    run_id = r.json()["run_id"]

    restarted = _client(tmp_path)
    assert restarted.get(f"/v1/datasets/{ds['dataset_id']}").status_code == 200
    assert restarted.get(f"/v1/runs/{run_id}").json()["status"] == "completed"


@pytest.mark.parametrize("size_mb", [2])
def test_upload_size_limit(tmp_path: Path, size_mb: int) -> None:
    client = _client(tmp_path, max_upload_mb=1)
    big = b"a\n" + b"1\n" * (size_mb * 1024 * 1024 // 2)
    r = client.post("/v1/datasets/upload", files=[("files", ("big.csv", big, "text/csv"))])
    assert r.status_code == 413
