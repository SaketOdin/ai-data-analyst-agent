"""Default Python sandbox adapter: a short-lived, resource-limited subprocess.

Layers, in order:

* static policy check (``policy.check_code``) before anything runs;
* a fresh temporary working directory, deleted afterwards;
* ``python -I`` (isolated mode) with a scrubbed environment: no API keys, no
  PYTHON* variables, HOME/TMP pointed at the temp dir;
* wall-clock timeout (process killed), and on POSIX: ``RLIMIT_AS`` memory cap,
  ``RLIMIT_CPU``, ``RLIMIT_FSIZE`` and ``RLIMIT_NOFILE``, plus a new session so the
  whole process group can be killed;
* in-process best-effort network block and an import allowlist for user code;
* JSON-only results (the parent never unpickles child output).

**This is not a hard security boundary.** A determined attacker with arbitrary code
execution in CPython can find ways around in-process restrictions. Production
deployments should run this adapter inside a container with gVisor/Firecracker,
no network namespace and a read-only root filesystem - see README "Security model".
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from daa.ports import SandboxResult
from daa.sandbox.policy import SandboxPolicyError, check_code

_CHILD = Path(__file__).with_name("child_runner.py")
_MAX_RESULT_BYTES = 2_000_000


def _posix_limits(memory_mb: int, cpu_s: int) -> Callable[[], None]:
    def apply() -> None:  # runs in the child between fork and exec
        if sys.platform != "win32":
            import resource

            mem = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))

    return apply


class LocalSubprocessSandbox:
    name = "local-subprocess"

    def __init__(
        self,
        *,
        allowed_imports: frozenset[str],
        timeout_s: float = 20.0,
        memory_mb: int = 2048,
        max_output_chars: int = 20_000,
        python: str | None = None,
    ) -> None:
        self.allowed_imports = allowed_imports
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.max_output_chars = max_output_chars
        self.python = python or sys.executable

    def limits(self) -> dict[str, Any]:
        posix = os.name == "posix"
        return {
            "timeout_s": self.timeout_s,
            "memory_mb": self.memory_mb if posix else None,
            "memory_limit_enforced": posix,
            "network": "blocked in-process (best effort)",
            "imports": sorted(self.allowed_imports),
        }

    def _env(self, workdir: str) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": workdir,
            "TMPDIR": workdir,
            "TEMP": workdir,
            "TMP": workdir,
            "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
        }
        if os.name == "nt":  # Windows needs these for the interpreter to start
            for key in ("SYSTEMROOT", "WINDIR", "COMSPEC"):
                if key in os.environ:
                    env[key] = os.environ[key]
        return env

    def run(self, code: str, inputs: dict[str, pd.DataFrame]) -> SandboxResult:
        start = time.perf_counter()
        limits = self.limits()
        try:
            check_code(code, self.allowed_imports)
        except SandboxPolicyError as e:
            return SandboxResult(ok=False, error=f"policy violation: {e}", limits=limits)

        with tempfile.TemporaryDirectory(prefix="daa-sbx-") as workdir:
            wd = Path(workdir)
            (wd / "inputs").mkdir()
            for name, frame in inputs.items():
                if not name.isidentifier():
                    return SandboxResult(ok=False, error=f"invalid input name {name!r}", limits=limits)
                frame.to_pickle(wd / "inputs" / f"{name}.pkl")
            spec = {
                "code": code,
                "inputs": list(inputs),
                "allowed_imports": sorted(self.allowed_imports),
                "max_output_chars": self.max_output_chars,
            }
            (wd / "spec.json").write_text(json.dumps(spec), encoding="utf-8")

            popen_kwargs: dict[str, Any] = {}
            if os.name == "posix":
                popen_kwargs["preexec_fn"] = _posix_limits(self.memory_mb, int(self.timeout_s) + 1)
                popen_kwargs["start_new_session"] = True
            try:
                proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
                    [self.python, "-I", str(_CHILD), workdir],
                    cwd=workdir,
                    env=self._env(workdir),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    stdin=subprocess.DEVNULL,
                    check=False,
                    **popen_kwargs,
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    ok=False,
                    error=f"execution exceeded the {self.timeout_s:g}s time limit and was killed",
                    duration_ms=(time.perf_counter() - start) * 1000,
                    limits=limits,
                )

            result_file = wd / "__daa_result__.json"
            duration = (time.perf_counter() - start) * 1000
            if not result_file.is_file():
                stderr = (proc.stderr or "").strip()[-1500:]
                reason = "killed (memory limit?)" if proc.returncode and proc.returncode < 0 else "crashed"
                return SandboxResult(
                    ok=False,
                    error=f"sandbox process {reason}, exit code {proc.returncode}: {stderr}",
                    duration_ms=duration,
                    limits=limits,
                )
            if result_file.stat().st_size > _MAX_RESULT_BYTES:
                return SandboxResult(ok=False, error="result too large", duration_ms=duration, limits=limits)
            payload = json.loads(result_file.read_text(encoding="utf-8"))
            return SandboxResult(
                ok=bool(payload.get("ok")),
                stdout=str(payload.get("stdout", "")),
                result=payload.get("result"),
                error=payload.get("error"),
                duration_ms=duration,
                limits=limits,
            )
