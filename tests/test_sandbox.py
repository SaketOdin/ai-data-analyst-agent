from __future__ import annotations

import os

import pandas as pd
import pytest

from daa.sandbox import local as local_mod
from daa.sandbox.local import LocalSubprocessSandbox
from daa.sandbox.policy import SandboxPolicyError, check_code

ALLOWED = frozenset({"math", "json", "pandas", "numpy", "scipy", "statistics"})


# --------------------------------------------------------------------------- static policy


@pytest.mark.parametrize(
    "code",
    [
        "result = df['x'].mean()",
        "import numpy as np\nresult = float(np.median(df.x))",
        "from scipy import stats\nresult = stats.pearsonr(df.x, df.y)[0]",
        "import math, json\nresult = json.dumps({'a': math.sqrt(4)})",
        "def f(v):\n    return v * 2\nresult = [f(i) for i in range(3)]",
        "result = df.groupby('g').agg(total=('x', 'sum')).reset_index()",
    ],
)
def test_policy_allows_analysis_code(code: str) -> None:
    check_code(code, ALLOWED)


@pytest.mark.parametrize(
    ("code", "fragment"),
    [
        ("import os", "import of 'os'"),
        ("import subprocess", "import of 'subprocess'"),
        ("from socket import socket", "import of 'socket'"),
        ("import importlib", "import of 'importlib'"),
        ("from . import x", "relative imports"),
        ("open('/etc/passwd').read()", "'open'"),
        ("eval('1+1')", "'eval'"),
        ("exec('x=1')", "'exec'"),
        ("__import__('os')", "'__import__'"),
        ("getattr(df, 'to_csv')('x.csv')", "'getattr'"),
        ("().__class__.__bases__[0].__subclasses__()", "dunder"),
        ("pd.io.common.os.system('id')", "attribute 'system'"),
        ("x = pd.io.common.os", "attribute 'os'"),
        ("df.to_csv('/tmp/leak.csv')", "attribute 'to_csv'"),
        ("pd.read_csv('/etc/passwd')", "attribute 'read_csv'"),
        ("np.load('x.npy')", "attribute 'load'"),
        ("import operator\nx = operator.attrgetter('__globals__')", "import of 'operator'"),
        ("x = '__class__'", "dunder names"),
        ("global x", "global/nonlocal"),
        ("def f(:\n  pass", "syntax error"),
    ],
)
def test_policy_rejects_escapes(code: str, fragment: str) -> None:
    with pytest.raises(SandboxPolicyError) as exc:
        check_code(code, ALLOWED)
    assert fragment in str(exc.value)


def test_policy_limits_code_size() -> None:
    with pytest.raises(SandboxPolicyError, match="too long"):
        check_code("x = 1\n" * 10_000, ALLOWED)


# --------------------------------------------------------------------------- subprocess sandbox


def test_runs_analysis_and_returns_json_result(sandbox: LocalSubprocessSandbox) -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2.0, 4.1, 5.9, 8.0]})
    res = sandbox.run(
        "fit = stats.linregress(df.x, df.y)\nprint('n =', len(df))\n"
        "result = {'slope': fit.slope, 'summary': df.describe(), 'col': df.y}",
        {"df": df},
    )
    assert res.ok, res.error
    assert res.stdout.strip() == "n = 4"
    assert res.result["slope"] == pytest.approx(1.98, abs=1e-6)
    assert res.result["summary"]["type"] == "dataframe"
    assert res.result["col"]["type"] == "series"


def test_reports_user_errors_with_traceback(sandbox: LocalSubprocessSandbox) -> None:
    res = sandbox.run("x = 1\nresult = x / 0", {})
    assert not res.ok
    assert "ZeroDivisionError" in (res.error or "")


def test_policy_violation_never_spawns_a_process(
    sandbox: LocalSubprocessSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise AssertionError("subprocess should not run")

    monkeypatch.setattr("daa.sandbox.local.subprocess.run", boom)
    res = sandbox.run("import os", {})
    assert not res.ok and "policy violation" in (res.error or "")


def test_runtime_guards_hold_even_if_static_policy_is_bypassed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defence in depth: the in-process import guard, network block and scrubbed env
    still apply when the AST check is (hypothetically) bypassed."""
    monkeypatch.setattr(local_mod, "check_code", lambda code, allowed: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-should-not-leak")

    blocked_import = LocalSubprocessSandbox(allowed_imports=ALLOWED, timeout_s=60).run("import os", {})
    assert not blocked_import.ok and "not allowed" in (blocked_import.error or "")

    permissive = LocalSubprocessSandbox(allowed_imports=ALLOWED | {"os", "socket"}, timeout_s=60)
    env = permissive.run("import os\nresult = os.environ.get('ANTHROPIC_API_KEY')", {})
    assert env.ok and env.result is None

    net = permissive.run("import socket\nsocket.create_connection(('example.com', 80), timeout=2)", {})
    assert not net.ok and "network access is disabled" in (net.error or "")


def test_wall_clock_timeout_kills_runaway_code() -> None:
    sbx = LocalSubprocessSandbox(allowed_imports=ALLOWED, timeout_s=8)
    res = sbx.run("while True:\n    pass", {})
    assert not res.ok and "time limit" in (res.error or "")


@pytest.mark.skipif(os.name != "posix", reason="RLIMIT_AS is only enforced on POSIX")
def test_memory_limit_on_posix() -> None:
    sbx = LocalSubprocessSandbox(allowed_imports=ALLOWED, timeout_s=60, memory_mb=1536)
    res = sbx.run("big = np.ones((400, 1024, 1024))\nresult = float(big.sum())", {})
    assert not res.ok


def test_invalid_input_name_rejected(sandbox: LocalSubprocessSandbox) -> None:
    res = sandbox.run("result = 1", {"bad name": pd.DataFrame()})
    assert not res.ok and "invalid input name" in (res.error or "")


def test_limits_are_reported_honestly(sandbox: LocalSubprocessSandbox) -> None:
    limits = sandbox.limits()
    assert limits["memory_limit_enforced"] == (os.name == "posix")
    assert "best effort" in limits["network"]
