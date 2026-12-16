"""Tests for the tool workspace sandbox + AutonomousSession workspace resolution.

The sandbox is the load-bearing safety boundary that lets a real, tool-using
Executor write files autonomously without being able to touch anything outside
the project workspace it was given. These tests pin that boundary.
"""

from __future__ import annotations

import os

import pytest

from dual_ai_orchestrator.cognitive_plane import tools
from dual_ai_orchestrator.cognitive_plane.tools import (
    SandboxViolation,
    execute_tool,
    get_sandbox_root,
    sandbox_root,
)


def test_write_inside_root_succeeds_and_creates_file(tmp_path) -> None:
    root = str(tmp_path / "ws")
    with sandbox_root(root):
        out = execute_tool("write_file", {"path": "paper/intro.md", "content": "hello"})
    assert "[成功]" in out
    assert (tmp_path / "ws" / "paper" / "intro.md").read_text(encoding="utf-8") == "hello"


def test_absolute_path_escape_is_rejected(tmp_path) -> None:
    root = str(tmp_path / "ws")
    target = tmp_path / "outside.txt"
    with sandbox_root(root):
        out = execute_tool("write_file", {"path": str(target), "content": "x"})
    assert "[错误]" in out and "越界" in out
    assert not target.exists()


def test_dotdot_escape_is_rejected(tmp_path) -> None:
    root = str(tmp_path / "ws")
    with sandbox_root(root):
        out = execute_tool("write_file", {"path": "../../evil.txt", "content": "x"})
    assert "[错误]" in out and "越界" in out
    assert not (tmp_path.parent / "evil.txt").exists()


def test_read_escape_is_rejected(tmp_path) -> None:
    root = str(tmp_path / "ws")
    secret = tmp_path / "secret.txt"
    secret.write_text("topsecret", encoding="utf-8")
    with sandbox_root(root):
        out = execute_tool("read_file", {"path": str(secret)})
    assert "[错误]" in out and "越界" in out
    assert "topsecret" not in out


def test_list_directory_confined_to_root(tmp_path) -> None:
    root = str(tmp_path / "ws")
    with sandbox_root(root):
        execute_tool("write_file", {"path": "a.txt", "content": "1"})
        out = execute_tool("list_directory", {"path": "."})
    assert "a.txt" in out


def test_sandbox_root_restored_after_context(tmp_path) -> None:
    assert get_sandbox_root() is None
    with sandbox_root(str(tmp_path / "ws")):
        assert get_sandbox_root() is not None
    assert get_sandbox_root() is None


def test_no_sandbox_falls_back_to_cwd_relative(tmp_path, monkeypatch) -> None:
    # Without a sandbox root, tools resolve against CWD (legacy Vibe behaviour).
    monkeypatch.chdir(tmp_path)
    out = execute_tool("write_file", {"path": "free.txt", "content": "ok"})
    assert "[成功]" in out
    assert (tmp_path / "free.txt").exists()


def test_workspace_resolution() -> None:
    from dual_ai_orchestrator.app.autonomous import (
        _resolve_workspace_dir,
        default_workspace_base,
    )

    base = default_workspace_base()
    # bare name -> under the base
    assert _resolve_workspace_dir("my_paper") == os.path.join(base, "my_paper")
    # None -> a default 'project' folder under the base
    assert _resolve_workspace_dir(None) == os.path.join(base, "project")
    # absolute path -> used as-is
    abs_path = os.path.normpath(os.path.abspath(os.sep + "tmp" + os.sep + "x"))
    assert _resolve_workspace_dir(abs_path) == abs_path


def test_workspace_base_env_override(monkeypatch, tmp_path) -> None:
    from dual_ai_orchestrator.app.autonomous import default_workspace_base

    monkeypatch.setenv("AIVIBER_WORKSPACE", str(tmp_path / "custom_ws"))
    assert default_workspace_base() == os.path.normpath(str(tmp_path / "custom_ws"))
