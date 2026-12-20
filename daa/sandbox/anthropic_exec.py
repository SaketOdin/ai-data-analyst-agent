"""Optional sandbox adapter backed by Anthropic's server-side code execution tool.

Instead of running the agent's Python locally, the code and its input DataFrames are
sent to an Anthropic-hosted container: inputs are uploaded with the Files API and
attached as ``container_upload`` blocks, and a short, separate Messages request asks
Claude to load them and run the code verbatim with the ``code_execution`` server
tool. The container is isolated and has no access to this host, which makes it a
real isolation boundary - at the cost of extra latency, tokens, and sending the
input rows to the API (see docs/adr/0002-sandbox-port.md).

The ``run_python`` tool contract is identical for both adapters, so the agent loop,
traces and tests do not change when you switch with ``DAA_SANDBOX_BACKEND=anthropic``.

Not exercised against the live API in CI; unit tests use a fake client.
"""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd

from daa.domain import Usage
from daa.llm.claude import FALLBACK_BETA, read_usage
from daa.ports import SandboxResult

CODE_EXECUTION_TOOL = {"type": "code_execution_20260521", "name": "code_execution"}
RESULT_MARKER = "DAA_RESULT:"
_MAX_PAUSE_RESUMES = 3

_INSTRUCTIONS = """You are a code runner, not an analyst. Use the code_execution tool to do the \
following and nothing else:
1. The attached files are CSV uploads named {files}. Locate them in the container and load each one \
with pandas into a variable named after the file stem (for example orders.csv -> orders).
2. Then run this Python code verbatim, without modifying it:
```python
{code}
```
3. Finally print one line: "{marker}" followed by json.dumps of the variable `result` \
(use default=str; print null if `result` is undefined).
Do not explain or summarise the output."""


class AnthropicCodeExecutionSandbox:
    name = "anthropic-code-execution"

    def __init__(self, *, model: str, effort: str = "low", max_tokens: int = 8000, client: Any = None) -> None:
        if client is None:
            from anthropic import Anthropic

            client = Anthropic()  # zero-arg: ANTHROPIC_API_KEY or an `ant auth login` profile
        self._client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def limits(self) -> dict[str, Any]:
        return {"isolation": "anthropic-hosted container", "network": "per Anthropic container policy"}

    def run(self, code: str, inputs: dict[str, pd.DataFrame]) -> SandboxResult:
        start = time.perf_counter()
        uploads: list[dict[str, Any]] = []
        for name, frame in inputs.items():
            meta = self._client.files.upload(
                file=(f"{name}.csv", frame.to_csv(index=False, lineterminator="\n").encode(), "text/csv")
            )
            uploads.append({"type": "container_upload", "file_id": meta.id})

        prompt = _INSTRUCTIONS.format(
            files=", ".join(f"{n}.csv" for n in inputs) or "(none)", code=code, marker=RESULT_MARKER
        )
        messages: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": prompt}, *uploads]}]
        usage = Usage()
        for _ in range(_MAX_PAUSE_RESUMES + 1):
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=[FALLBACK_BETA],
                fallbacks="default",
                tools=[CODE_EXECUTION_TOOL],
                messages=messages,
            )
            usage = usage + read_usage(response)
            if response.stop_reason != "pause_turn":
                break
            # Long server-tool turn: send the paused content back unchanged so it resumes.
            messages.append({"role": "assistant", "content": response.content})
        duration = (time.perf_counter() - start) * 1000
        if response.stop_reason == "refusal":
            return SandboxResult(
                ok=False, error="hosted code execution was declined", duration_ms=duration, usage=usage
            )
        if response.stop_reason == "max_tokens":
            return SandboxResult(ok=False, error="hosted run hit max_tokens", duration_ms=duration, usage=usage)
        return _parse_execution(response, duration, usage, self.limits())


def _parse_execution(response: Any, duration: float, usage: Usage, limits: dict[str, Any]) -> SandboxResult:
    """Pull stdout/stderr from the last code-execution result block."""
    stdout, stderr, return_code, tool_error = "", "", None, None
    for block in response.content:
        btype = getattr(block, "type", None)
        if btype in ("bash_code_execution_tool_result", "code_execution_tool_result"):
            content = block.content
            if getattr(content, "type", "").endswith("_error"):
                tool_error = str(getattr(content, "error_code", "tool error"))
                continue
            stdout = str(getattr(content, "stdout", "") or "")
            stderr = str(getattr(content, "stderr", "") or "")
            return_code = getattr(content, "return_code", None)
    if tool_error and not stdout:
        return SandboxResult(
            ok=False, error=f"code execution tool error: {tool_error}", duration_ms=duration, usage=usage, limits=limits
        )

    result: Any = None
    kept: list[str] = []
    for line in stdout.splitlines():
        if line.startswith(RESULT_MARKER):
            try:
                result = json.loads(line[len(RESULT_MARKER) :].strip())
            except json.JSONDecodeError:
                result = line[len(RESULT_MARKER) :].strip()
        else:
            kept.append(line)
    ok = return_code in (0, None) and not stderr.strip().startswith("Traceback")
    return SandboxResult(
        ok=ok,
        stdout="\n".join(kept),
        result=result,
        error=None if ok else (stderr.strip()[-2000:] or f"exit code {return_code}"),
        duration_ms=duration,
        usage=usage,
        limits=limits,
    )
