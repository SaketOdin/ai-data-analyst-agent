"""Composition root: the one place that picks concrete adapters from settings."""

from __future__ import annotations

from dataclasses import dataclass

from daa.agent.orchestrator import Orchestrator
from daa.config import Settings
from daa.data.catalog import FileCatalog, InMemoryCatalog
from daa.llm.fake import DemoLLM
from daa.ports import LLM, DatasetCatalog, RunStore, Sandbox
from daa.runs import InMemoryRunStore, SqliteRunStore
from daa.services import AnalystService


@dataclass
class Container:
    settings: Settings
    llm: LLM
    sandbox: Sandbox
    catalog: DatasetCatalog
    runs: RunStore
    orchestrator: Orchestrator
    service: AnalystService


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "claude":
        from daa.llm.claude import ClaudeLLM

        return ClaudeLLM(settings.claude_model, settings.claude_effort, settings.claude_max_tokens)
    return DemoLLM()


def build_sandbox(settings: Settings) -> Sandbox:
    if settings.sandbox_backend == "anthropic":
        from daa.sandbox.anthropic_exec import AnthropicCodeExecutionSandbox

        return AnthropicCodeExecutionSandbox(model=settings.claude_model, effort="low")
    from daa.sandbox.local import LocalSubprocessSandbox

    return LocalSubprocessSandbox(
        allowed_imports=settings.allowed_imports(),
        timeout_s=settings.sandbox_timeout_s,
        memory_mb=settings.sandbox_memory_mb,
        max_output_chars=settings.sandbox_max_output_chars,
    )


def build_container(
    settings: Settings,
    *,
    llm: LLM | None = None,
    sandbox: Sandbox | None = None,
    persistent: bool = True,
) -> Container:
    """``llm`` / ``sandbox`` overrides are how tests and the eval inject fakes.
    ``persistent=False`` keeps the catalog and run store in memory."""
    llm = llm or build_llm(settings)
    sandbox = sandbox or build_sandbox(settings)
    catalog: DatasetCatalog
    runs: RunStore
    if persistent:
        catalog = FileCatalog(settings.data_dir / "catalog.json", settings.sql_timeout_s)
        runs = SqliteRunStore(settings.data_dir / "runs.db")
    else:
        catalog, runs = InMemoryCatalog(), InMemoryRunStore()
    orchestrator = Orchestrator(
        llm=llm, sandbox=sandbox, settings=settings, artifacts_dir=settings.data_dir / "artifacts"
    )
    service = AnalystService(settings=settings, catalog=catalog, runs=runs, orchestrator=orchestrator)
    return Container(settings, llm, sandbox, catalog, runs, orchestrator, service)
