"""Escalation event/context shape invariants (regression guard for the refactor).

Every human-escalation point routes through `_emit_escalation` and every Incident
context through `_make_escalation_context`, so these tests lock the uniform shape
(no field drift) and the bug fix where claim- and decision-escalations now share
one resumable session_id (was hardcoded "auto-autonomous" for claims).
"""

from __future__ import annotations

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import ClaimRisk
from dual_ai_orchestrator.control_plane.escalation_gateway import EscalationCategory


def _bare_session(project_id: str = "my_paper") -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s.project_id = project_id
    s._state = _SessionState()
    s._state.rounds_total = 2
    s._state.tools_called = 5
    s._emitted: list[dict] = []
    s._emit = s._emitted.append  # type: ignore[method-assign]
    return s


# --- _emit_escalation uniform shape ----------------------------------------
def test_emit_escalation_has_all_common_fields():
    s = _bare_session()
    s._emit_escalation("某原因", level="P3")
    ev = s._emitted[0]
    for key in ("type", "reason", "level", "irreversible", "message",
                "options", "completed_rounds", "tools_called"):
        assert key in ev, f"escalation event missing {key}"
    assert ev["type"] == "escalation"
    assert ev["options"] == ["resume", "abort"]
    assert ev["completed_rounds"] == 2 and ev["tools_called"] == 5
    # incident_id omitted when not supplied
    assert "incident_id" not in ev


def test_emit_escalation_includes_incident_id_when_given():
    s = _bare_session()
    s._emit_escalation("x", level="P4", irreversible=True, incident_id="inc-1")
    assert s._emitted[0]["incident_id"] == "inc-1"
    assert s._emitted[0]["irreversible"] is True


def test_emit_escalation_default_message():
    s = _bare_session()
    s._emit_escalation("需要确认某事")
    assert "需要确认某事" in s._emitted[0]["message"]


# --- _make_escalation_context shares one resumable session ------------------
def test_decision_and_claim_contexts_share_session_id():
    s = _bare_session("paper_x")
    decision_ctx = s._make_escalation_context(
        seq=2, kind="decision", category=EscalationCategory.PERMISSION_P3_DIRECTION,
        failure_category="decision_P3", what_happened="w", suggested_human_action="a",
        cause_signature="decision:x",
    )
    claim_ctx = s._make_escalation_context(
        seq=2, kind="round", category=EscalationCategory.CLAIM_INTEGRITY,
        failure_category="verifier_escalation", what_happened="w", suggested_human_action="a",
        cause_signature="verifier:y",
    )
    # the bug fix: both point at the same project-scoped resumable session
    assert decision_ctx.safe_resume_point.session_id == "auto-paper_x"
    assert claim_ctx.safe_resume_point.session_id == "auto-paper_x"
    # but keep their distinct namespaced ids
    assert decision_ctx.safe_resume_point.checkpoint_id == "auto-decision-2"
    assert claim_ctx.safe_resume_point.checkpoint_id == "auto-round-2"
    assert decision_ctx.task_id == "decision-2"
    assert claim_ctx.task_id == "round-2"


def test_context_project_id_propagates():
    s = _bare_session("paper_y")
    ctx = s._make_escalation_context(
        seq=1, kind="round", category=EscalationCategory.CLAIM_INTEGRITY,
        failure_category="verifier_escalation", what_happened="w",
        suggested_human_action="a", cause_signature="c",
    )
    assert ctx.project_id == "paper_y"
    assert ctx.safe_resume_point.session_id == "auto-paper_y"
