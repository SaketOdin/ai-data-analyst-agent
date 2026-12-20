"""Static policy check for model-written Python, run *before* any process is spawned.

This is a speed bump, not a security boundary (see README "Security model"): Python
is too dynamic to sandbox reliably by inspecting source. It rejects the obvious
escapes early, with a clear message the model can act on, and keeps the common
"analysis" subset of Python working. The real containment comes from the process
limits in ``LocalSubprocessSandbox`` and, in production, from running the sandbox
in a container / gVisor with no network and no secrets.
"""

from __future__ import annotations

import ast

FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "memoryview",
        "__builtins__",
        "__loader__",
        "__spec__",
    }
)

# Attribute names that lead to the filesystem, processes, the network or interpreter
# internals, even when reached through an allowed library (e.g. ``pd.io.common.os``).
FORBIDDEN_ATTRS = frozenset(
    {
        # modules re-exported by libraries
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "importlib",
        "ctypes",
        "builtins",
        "io",
        "pickle",
        "marshal",
        "urllib",
        "requests",
        "http",
        "ftplib",
        "tempfile",
        "glob",
        "multiprocessing",
        "threading",
        "resource",
        "pty",
        "platform",
        # process / file primitives
        "system",
        "popen",
        "spawn",
        "fork",
        "execv",
        "execve",
        "remove",
        "unlink",
        "rmdir",
        "rmtree",
        "chmod",
        "chown",
        "kill",
        "environ",
        "getenv",
        "putenv",
        # pandas / numpy I/O
        "read_csv",
        "read_table",
        "read_fwf",
        "read_json",
        "read_html",
        "read_xml",
        "read_excel",
        "read_parquet",
        "read_feather",
        "read_orc",
        "read_pickle",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_hdf",
        "read_stata",
        "read_sas",
        "read_spss",
        "read_clipboard",
        "to_csv",
        "to_json",
        "to_html",
        "to_xml",
        "to_excel",
        "to_parquet",
        "to_feather",
        "to_orc",
        "to_pickle",
        "to_sql",
        "to_hdf",
        "to_stata",
        "to_clipboard",
        "to_latex",
        "load",
        "save",
        "savez",
        "savez_compressed",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "DataSource",
    }
)


class SandboxPolicyError(ValueError):
    pass


def check_code(code: str, allowed_imports: frozenset[str], *, max_chars: int = 20_000) -> None:
    """Raise :class:`SandboxPolicyError` describing the first violation found."""
    if len(code) > max_chars:
        raise SandboxPolicyError(f"code is too long ({len(code)} > {max_chars} characters)")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        raise SandboxPolicyError(f"syntax error on line {e.lineno}: {e.msg}") from e

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(alias.name, allowed_imports)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise SandboxPolicyError("relative imports are not allowed")
            _check_module(node.module or "", allowed_imports)
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise SandboxPolicyError(f"use of {node.id!r} is not allowed in the sandbox")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise SandboxPolicyError(f"dunder attribute access ({node.attr}) is not allowed")
            if node.attr in FORBIDDEN_ATTRS:
                raise SandboxPolicyError(
                    f"attribute {node.attr!r} is not allowed (no file, network or process access; "
                    "data is provided as DataFrames)"
                )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            # Blocks string-based dunder tricks such as operator.attrgetter("__class__").
            if any(part.startswith("__") and part.endswith("__") for part in node.value.split(".")):
                raise SandboxPolicyError("dunder names in strings are not allowed")
        elif isinstance(node, ast.Global | ast.Nonlocal):
            raise SandboxPolicyError("global/nonlocal statements are not allowed")


def _check_module(name: str, allowed: frozenset[str]) -> None:
    root = name.split(".", 1)[0]
    if root not in allowed:
        raise SandboxPolicyError(f"import of {name!r} is not allowed; allowed modules: {', '.join(sorted(allowed))}")
