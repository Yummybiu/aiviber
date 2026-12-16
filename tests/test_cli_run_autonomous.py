"""Tests for the `run-autonomous` CLI command (offline paths).

Feature: aiviber-ide-decision-bridge (polish round — make the loop launchable)

Exercises the deterministic, network-free branches: the command is registered,
and a missing Project / Constitution fails cleanly with exit code 2 *before* any
provider is loaded (so no API key / network is needed).
"""

from __future__ import annotations

import json

from dual_ai_orchestrator.app.cli import build_parser, run_cli


def test_run_autonomous_registered() -> None:
    parser = build_parser()
    # argparse exposes subparsers via the _SubParsersAction choices map.
    sub = next(
        a for a in parser._actions if hasattr(a, "choices") and a.choices
    )
    assert "run-autonomous" in sub.choices


def test_run_autonomous_missing_project_exits_2(capsys, tmp_path) -> None:
    db = str(tmp_path / "auto.db")
    code = run_cli(["--db", db, "run-autonomous", "--project", "nope"])
    assert code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["command"] == "run-autonomous"
    assert "nope" in out["error"]
