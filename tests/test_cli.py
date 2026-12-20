from __future__ import annotations

import json
from pathlib import Path

import pytest
import structlog

from daa import cli
from daa.config import get_settings


def test_cli_sample_ask_and_show_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DAA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DAA_CHARTS_PNG", "false")
    get_settings.cache_clear()
    try:
        assert cli.main(["sample"]) == 0
        dataset_id = capsys.readouterr().out.strip()
        assert dataset_id.startswith("ds_")

        assert cli.main(["ask", dataset_id, "How many rows?", "--json"]) == 0
        run = json.loads(capsys.readouterr().out)
        assert run["status"] == "completed" and run["verification"]["status"] == "passed"

        assert cli.main(["run", run["run_id"]]) == 0
        assert json.loads(capsys.readouterr().out)["run_id"] == run["run_id"]

        assert cli.main(["ask", "ds_nope", "x"]) == 2
    finally:
        get_settings.cache_clear()
        structlog.reset_defaults()  # the CLI bound logging to the captured stderr
