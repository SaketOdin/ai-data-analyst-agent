"""Typed configuration loaded from environment variables (prefix ``DAA_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_ALLOWED_IMPORTS = (
    "math,statistics,json,re,datetime,collections,itertools,functools,decimal,fractions,pandas,numpy,scipy,statsmodels"
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DAA_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "ai-data-analyst-agent"
    data_dir: Path = Path("var")

    # --- LLM: "fake" is a deterministic offline stand-in; "claude" calls the API.
    llm_provider: Literal["fake", "claude"] = "fake"
    claude_model: str = "claude-opus-5-5"
    claude_effort: Effort = "medium"
    claude_max_tokens: int = 16000

    # --- Agent budgets (per question)
    agent_max_steps: int = 12  # LLM turns
    agent_max_tool_calls: int = 24
    agent_max_reanalysis: int = 2  # times the verifier may send the agent back
    agent_max_cost_usd: float = 1.00

    # --- SQL safety
    sql_max_rows: int = 200  # rows returned to the model per query
    sql_timeout_s: float = 10.0
    sandbox_max_input_rows: int = 200_000  # rows a run_python input may load

    # --- Python sandbox
    sandbox_backend: Literal["local", "anthropic"] = "local"
    sandbox_timeout_s: float = 20.0
    sandbox_memory_mb: int = 2048  # RLIMIT_AS (virtual memory) on POSIX only
    sandbox_allowed_imports: str = DEFAULT_ALLOWED_IMPORTS
    sandbox_max_output_chars: int = 20_000

    # --- Verification
    verify_rel_tolerance: float = 0.005

    # --- Charts
    charts_png: bool = True  # needs the `png` extra (matplotlib)
    chart_max_points: int = 500

    # --- Data sources
    max_upload_mb: int = 50
    # Directories a client may point the "connect SQLite" endpoint at. Anything else is
    # refused so the API cannot be used to read arbitrary files on the server.
    allowed_db_dirs: str = "data"
    postgres_enabled: bool = False

    # --- API
    # Comma-separated API keys. Empty disables auth (local dev only).
    api_keys: str = Field(default="")

    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:4317"

    def allowed_imports(self) -> frozenset[str]:
        return frozenset(m.strip() for m in self.sandbox_allowed_imports.split(",") if m.strip())

    def allowed_db_paths(self) -> list[Path]:
        return [Path(p.strip()).resolve() for p in self.allowed_db_dirs.split(",") if p.strip()]

    def api_key_set(self) -> frozenset[str]:
        return frozenset(k.strip() for k in self.api_keys.split(",") if k.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
