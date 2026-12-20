"""Bootstrap executed inside the sandbox subprocess (``python -I child_runner.py <workdir>``).

Runs with a scrubbed environment in a temporary working directory. Order matters:

1. pre-import the allowed analysis libraries (they need os/sys/etc. internally);
2. disable networking (best effort: ``socket`` constructors raise);
3. install an import hook that enforces the allowlist for *user code only*;
4. load the input DataFrames (pickles written by the trusted parent);
5. ``exec`` the user code with restricted builtins and captured stdout;
6. write ``{"ok", "stdout", "result", "error"}`` as JSON to ``__daa_result__.json``.

The parent never unpickles anything the child produces: results come back as JSON.
This file must stay self-contained (standard library + the analysis libraries only).
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

USER_MODULE = "__daa_user__"
MAX_RESULT_ROWS = 50


def _preload(allowed: list[str]) -> dict[str, Any]:
    loaded: dict[str, Any] = {}
    for name in ("numpy", "pandas", "scipy", "scipy.stats", "statsmodels.api"):
        if name.split(".")[0] in allowed:
            with contextlib.suppress(ImportError):
                loaded[name] = __import__(name, fromlist=["_"])
    return loaded


def _disable_network() -> None:
    import socket

    def _blocked(*_a: Any, **_k: Any) -> Any:
        raise PermissionError("network access is disabled in the sandbox")

    socket.socket = _blocked  # type: ignore[assignment,misc]
    socket.create_connection = _blocked
    socket.getaddrinfo = _blocked
    socket.socketpair = _blocked


def _install_import_guard(allowed: set[str]) -> Any:
    real_import = builtins.__import__

    def guarded_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        importer = (globals or {}).get("__name__")
        if importer == USER_MODULE and (level or name.split(".", 1)[0] not in allowed):
            raise ImportError(f"import of {name!r} is not allowed in the sandbox")
        return real_import(name, globals, locals, fromlist, level)

    builtins.__import__ = guarded_import
    return guarded_import


def _restricted_builtins(guarded_import: Any) -> dict[str, Any]:
    banned = {
        "open",
        "eval",
        "exec",
        "compile",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
    }
    safe = {k: v for k, v in vars(builtins).items() if k not in banned}
    safe["__import__"] = guarded_import
    return safe


def to_jsonable(value: Any, depth: int = 0) -> Any:
    if depth > 6:
        return str(value)
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    mod = type(value).__module__.split(".")[0]
    if mod == "pandas":
        import pandas as pd

        if isinstance(value, pd.DataFrame):
            head = value.head(MAX_RESULT_ROWS)
            return {
                "type": "dataframe",
                "shape": list(value.shape),
                "columns": [str(c) for c in head.columns],
                "rows": [[to_jsonable(v, depth + 1) for v in row] for row in head.itertuples(index=False)],
                "index": [to_jsonable(i, depth + 1) for i in head.index],
            }
        if isinstance(value, pd.Series):
            shead = value.head(MAX_RESULT_ROWS)
            return {
                "type": "series",
                "name": None if value.name is None else str(value.name),
                "length": int(len(value)),
                "values": {str(k): to_jsonable(v, depth + 1) for k, v in shead.items()},
            }
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
    if mod == "numpy" and hasattr(value, "tolist"):
        return to_jsonable(value.tolist(), depth + 1)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, depth + 1) for k, v in list(value.items())[:200]}
    if isinstance(value, list | tuple | set | frozenset):
        return [to_jsonable(v, depth + 1) for v in list(value)[:200]]
    if hasattr(value, "item"):
        with contextlib.suppress(Exception):
            return to_jsonable(value.item(), depth + 1)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def main() -> int:
    workdir = Path(sys.argv[1])
    spec = json.loads((workdir / "spec.json").read_text(encoding="utf-8"))
    allowed = set(spec["allowed_imports"])
    max_out = int(spec["max_output_chars"])
    out_path = workdir / "__daa_result__.json"

    loaded = _preload(sorted(allowed))
    import pickle  # trusted parent-written inputs only

    inputs: dict[str, Any] = {}
    for name in spec["inputs"]:
        with (workdir / "inputs" / f"{name}.pkl").open("rb") as f:
            inputs[name] = pickle.load(f)

    _disable_network()
    guarded = _install_import_guard(allowed)

    namespace: dict[str, Any] = {"__name__": USER_MODULE, "__builtins__": _restricted_builtins(guarded)}
    if "pandas" in loaded:
        namespace["pd"] = loaded["pandas"]
    if "numpy" in loaded:
        namespace["np"] = loaded["numpy"]
    if "scipy.stats" in loaded:
        namespace["stats"] = loaded["scipy.stats"]
    namespace.update(inputs)

    buf = io.StringIO()
    payload: dict[str, Any] = {"ok": True, "error": None}
    try:
        code_obj = builtins.compile(spec["code"], "<analysis>", "exec")
        with contextlib.redirect_stdout(buf):
            builtins.exec(code_obj, namespace)
        payload["result"] = to_jsonable(namespace.get("result"))
    except BaseException as e:  # noqa: BLE001 - report every failure back to the model
        tb = traceback.format_exception(type(e), e, e.__traceback__)
        user_frames = [line for line in tb if "<analysis>" in line or not line.startswith("  File")]
        payload.update(ok=False, result=None, error="".join(user_frames[-6:]).strip()[-2000:])
    stdout = buf.getvalue()
    payload["stdout"] = stdout if len(stdout) <= max_out else stdout[:max_out] + "\n...[truncated]"
    out_path.write_text(json.dumps(payload, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
