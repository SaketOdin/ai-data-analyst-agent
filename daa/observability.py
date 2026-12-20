"""Structured logging, Prometheus metrics and optional OpenTelemetry tracing."""

from __future__ import annotations

import logging
import sys
from typing import Any, TextIO

import structlog
from prometheus_client import Counter, Histogram

REQUESTS = Counter("daa_http_requests_total", "HTTP requests", ["route", "method", "status"])
REQUEST_LATENCY = Histogram(
    "daa_http_request_seconds", "HTTP request latency", ["route"], buckets=(0.01, 0.05, 0.1, 0.5, 1, 5, 15, 60, 180)
)
RUNS = Counter("daa_runs_total", "Agent runs by final status", ["status"])
RUN_LATENCY = Histogram("daa_run_seconds", "End-to-end agent run latency", buckets=(1, 2, 5, 10, 20, 40, 80, 160, 320))
RUN_COST = Histogram(
    "daa_run_cost_usd", "Estimated cost per question", buckets=(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2)
)
LLM_TOKENS = Counter("daa_llm_tokens_total", "LLM tokens", ["kind"])
LLM_CALLS = Counter("daa_llm_calls_total", "LLM calls by stop reason", ["stop_reason"])
TOOL_CALLS = Counter("daa_tool_calls_total", "Tool calls", ["tool", "outcome"])
TOOL_LATENCY = Histogram("daa_tool_seconds", "Tool latency", ["tool"], buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 30))
SQL_BLOCKED = Counter("daa_sql_blocked_total", "Statements rejected by the SQL guard", ["reason"])
VERIFICATIONS = Counter("daa_verifications_total", "Verification outcomes", ["status"])


def configure_logging(env: str, stream: TextIO | None = None) -> None:
    """JSON logs in prod, console logs otherwise. ``stream`` defaults to stdout; the CLI
    passes stderr so its stdout stays machine-readable."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=stream)
    renderer: Any = (
        structlog.processors.JSONRenderer() if env == "prod" else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        logger_factory=structlog.PrintLoggerFactory(file=stream or sys.stdout),
    )


def configure_tracing(app: Any, service_name: str, endpoint: str) -> None:
    """Export traces over OTLP. Requires the ``otel`` extra."""
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app)
