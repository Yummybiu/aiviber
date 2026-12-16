"""Regression: the PermissionGate must hold a CostSentinel so P2 tools can gate.

Found by a real multi-stage run that crashed with
"PermissionGate cannot gate a P2 action without a CostSentinel" — _wire_db built
the gate *before* (and without) the CostSentinel, so any cost-bearing (P2) tool
call (run_command / a tool falling through to the RUN_EXPERIMENT default) aborted
the whole session. These tests lock the wiring + that gating a P2 tool succeeds.
"""

from __future__ import annotations

import os
import tempfile

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState, project_db_path
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import EvidenceFirewall
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import ProviderRef
from dual_ai_orchestrator.control_plane.permission_gate import ActionKind
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


def _wired_session(ws: str) -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s.project_id = "p"
    s.budget_limit = 5.0
    s._db_path = project_db_path(ws)
    s._state = _SessionState()
    s._emitted: list[dict] = []
    s._emit = s._emitted.append  # type: ignore[method-assign]
    # _wire_db also builds the verification pipeline, which needs these.
    sup = ProviderRef(provider="deepseek", model="deepseek-v4")
    ex = ProviderRef(provider="kiro", model="claude-sonnet-4.6")
    s._evidence_firewall = EvidenceFirewall(sup, verifier_candidates=(ex,))
    s._verifier_role = VerifierRole(FakeProviderAdapter(scripted_responses=[]))
    s._wire_db()
    return s


def test_wire_db_gives_gate_a_cost_sentinel():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as ws:
        s = _wired_session(ws)
        try:
            assert s._cost_sentinel is not None
            # the gate must be holding that same sentinel (not None)
            assert s._permission_gate._cost_sentinel is s._cost_sentinel
        finally:
            s._conn.close()


def test_gate_p2_tool_does_not_crash():
    # run_command → RUN_EXPERIMENT (P2). Before the fix this raised
    # "cannot gate a P2 action without a CostSentinel".
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as ws:
        s = _wired_session(ws)
        try:
            s._gate_tool_call({"type": "tool_call", "name": "run_command",
                               "args": {"command": "echo hi"}})
            # a PERMISSION_DECIDED event was recorded (gating completed)
            from dual_ai_orchestrator.common.models import EventType
            evs = s._event_store.query(project_id="p", event_type=EventType.PERMISSION_DECIDED)
            assert evs, "gating a P2 tool should record a PERMISSION_DECIDED event"
        finally:
            s._conn.close()


def test_gate_unknown_tool_defaults_to_p2_and_still_gates():
    # An unmapped tool name falls through to RUN_EXPERIMENT (P2) — must not crash.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as ws:
        s = _wired_session(ws)
        try:
            s._gate_tool_call({"type": "tool_call", "name": "some_new_tool", "args": {}})
        finally:
            s._conn.close()
