"""ASGI entry point: ``uvicorn --factory daa.main:create_app``."""

from __future__ import annotations

from fastapi import FastAPI

from daa.api import build_router, install_ops_routes
from daa.config import Settings, get_settings
from daa.container import Container, build_container
from daa.observability import configure_logging, configure_tracing


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.env)
    container = container or build_container(settings)
    app = FastAPI(
        title="AI Data Analyst Agent",
        version="0.1.0",
        description="Ask questions about your data in plain English; get SQL, Python analysis, charts "
        "and a verified answer.",
    )
    app.state.container = container
    install_ops_routes(app, container)
    app.include_router(build_router(container))
    if settings.otel_enabled:
        configure_tracing(app, settings.service_name, settings.otel_endpoint)
    return app
