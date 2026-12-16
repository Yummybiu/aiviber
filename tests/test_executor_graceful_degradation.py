"""Executor-phase graceful degradation (found in a real multi-stage run).

A single Executor turn running out of tool turns raised
"executor: exceeded max tool turns" — which aborted the *entire* project. One
stage being operation-heavy should not kill a 7-stage run. This test locks that
_run_executor_phase swallows the failure, surfaces a warning, and returns a
continuation note instead of propagating the exception.
"""

from __future__ import annotations

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState


class _BoomExecutor:
    """An executor whose tool loop always exhausts its turns / errors."""

    def tool_loop_invoke(self, messages, tools, *, max_turns=16, on_event=None, on_tool_call=None):
        raise RuntimeError("exceeded max tool turns (16) without final answer")


def _session_with_executor(ex) -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s.workspace_dir = "."
    s.project_id = "p"
    s._state = _SessionState()
    s._executor_adapter = ex
    s._intercept_tool_call = lambda *a, **k: None
    s._emitted: list[dict] = []
    s._emit = s._emitted.append  # type: ignore[method-assign]
    s._record_event = lambda *a, **k: None  # type: ignore[method-assign]
    return s


def test_executor_failure_does_not_propagate():
    s = _session_with_executor(_BoomExecutor())
    # must not raise
    result, claims = s._run_executor_phase(1, "do something")
    assert isinstance(result, str)
    assert "未能正常收尾" in result
    assert claims == []


def test_executor_failure_emits_warning_and_done():
    s = _session_with_executor(_BoomExecutor())
    s._run_executor_phase(2, "do something")
    types = [e["type"] for e in s._emitted]
    assert "warning" in types  # surfaced, not silent
    assert "executor_done" in types  # round still wraps up so the loop continues


def test_normal_executor_unaffected():
    class _OK:
        def tool_loop_invoke(self, messages, tools, *, max_turns=16, on_event=None, on_tool_call=None):
            return "完成了工作"
    s = _session_with_executor(_OK())
    result, claims = s._run_executor_phase(1, "x")
    assert result == "完成了工作"
