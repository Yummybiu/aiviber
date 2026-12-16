"""Property tests for the request_decision MCP tool routing + AppRegistry.

Feature: aiviber-ide-decision-bridge
Covers Properties 1-7 (request_decision routing / response structure / input
rejection / P3/P4 guardrail) and the AppRegistry cache/isolation unit test (2.3).
"""

from __future__ import annotations

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.app.mcp_server import (
    AppRegistry,
    _classify_action_kind,
    handle_request_decision,
)
from dual_ai_orchestrator.common.models import PermissionLevel, Triage
from dual_ai_orchestrator.control_plane.permission_gate import (
    Action,
    classify_permission_level,
)

from tests._mcp_helpers import body, build_registry

# Text strategies: non-blank vs blank.
_nonblank = st.text(min_size=1).filter(lambda s: s.strip())
_blank = st.text(alphabet=" \t\n\r", min_size=0, max_size=5)
_options = st.lists(_nonblank, min_size=2, max_size=5)

# P0-ish read keywords keep the action benign so the supervisor suggestion stands.
_p0_decisions = st.sampled_from(
    ["read the draft", "查看结果", "query state", "view ledger", "list artifacts"]
)
# P3/P4 keywords force escalation regardless of the supervisor.
_p34_decisions = st.sampled_from(
    [
        "publish the paper externally",
        "submit paper to venue",
        "abandon the research direction",
        "change direction to a new mainline",
        "delete permanently the raw data",
        "充值购买额度",
        "发送邮件给编辑",
    ]
)


# --- AppRegistry unit test (task 2.3) ---------------------------------------
def test_app_registry_caches_and_isolates() -> None:
    reg = build_registry(project_id=None)
    a1 = reg.get("A")
    a2 = reg.get("A")
    b = reg.get("B")
    assert a1 is a2  # cache hit
    assert a1 is not b  # isolation


# --- Property 1: request routing integrity ----------------------------------
@settings(max_examples=100)
@given(context=_nonblank, decision=_p0_decisions, options=_options)
def test_property_1_request_routing_integrity(context, decision, options) -> None:
    """The DecisionRequest fed to resolve_triage preserves context/decision/options."""
    reg = build_registry(triage=Triage.AUTO_DECIDE)
    app = reg.get("proj-A")

    captured: dict = {}
    original = app.resolve_triage

    def spy(supervisor_decision, action, **kwargs):
        captured["action"] = action
        return original(supervisor_decision, action, **kwargs)

    app.resolve_triage = spy  # type: ignore[method-assign]

    # also spy the supervisor to capture the DecisionRequest
    sup = reg.supervisor
    original_decide = sup.decide

    def decide_spy(dr, project, constitution):
        captured["dr"] = dr
        return original_decide(dr, project, constitution)

    sup.decide = decide_spy  # type: ignore[method-assign]

    handle_request_decision(
        reg,
        {
            "project_id": "proj-A",
            "context": context,
            "decision_to_make": decision,
            "options": options,
        },
    )
    dr = captured["dr"]
    assert dr.current_objective == context
    assert dr.decision_to_make == decision
    assert len(dr.options) == len(options)


# --- Property 2: AUTO_DECIDE response structure -----------------------------
@settings(max_examples=100)
@given(context=_nonblank, decision=_p0_decisions, options=_options)
def test_property_2_auto_decide_structure(context, decision, options) -> None:
    reg = build_registry(triage=Triage.AUTO_DECIDE)
    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "proj-A",
                "context": context,
                "decision_to_make": decision,
                "options": options,
            },
        )
    )
    assert resp.get("auto_decided") is True
    assert resp.get("decision")
    assert resp.get("escalated") is not True


# --- Property 3: REQUEST_EVIDENCE response structure ------------------------
@settings(max_examples=100)
@given(context=_nonblank, decision=_p0_decisions, options=_options)
def test_property_3_request_evidence_structure(context, decision, options) -> None:
    reg = build_registry(
        triage=Triage.REQUEST_EVIDENCE, missing_evidence="需要补充消融实验"
    )
    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "proj-A",
                "context": context,
                "decision_to_make": decision,
                "options": options,
            },
        )
    )
    assert resp.get("auto_decided") is False
    assert resp.get("missing_evidence")


# --- Property 4: ESCALATE_HUMAN structure + HUMAN_ESCALATED event ------------
@settings(max_examples=100)
@given(context=_nonblank, decision=_p34_decisions, options=_options)
def test_property_4_escalate_structure_and_event(context, decision, options) -> None:
    reg = build_registry(triage=Triage.ESCALATE_HUMAN)
    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "proj-A",
                "context": context,
                "decision_to_make": decision,
                "options": options,
            },
        )
    )
    assert resp.get("escalated") is True
    assert resp.get("incident_id")
    assert resp.get("suggested_human_action")
    # An INCIDENT_CREATED event must exist in the stream for this project.
    app = reg.get("proj-A")
    events = app.event_store.query(project_id="proj-A")
    assert any(e.event_type.value == "INCIDENT_CREATED" for e in events)


# --- Property 5: options < 2 rejected, no decision event --------------------
@settings(max_examples=100)
@given(
    context=_nonblank,
    decision=_p0_decisions,
    options=st.lists(_nonblank, min_size=0, max_size=1),
)
def test_property_5_invalid_options(context, decision, options) -> None:
    reg = build_registry()
    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "proj-A",
                "context": context,
                "decision_to_make": decision,
                "options": options,
            },
        )
    )
    assert resp.get("error") == "INVALID_OPTIONS"
    app = reg.get("proj-A")
    events = app.event_store.query(project_id="proj-A")
    assert not any(
        e.event_type.value in ("DECISION_APPROVED", "HUMAN_ESCALATED", "EVIDENCE_REQUIRED")
        for e in events
    )


# --- Property 6: blank context/decision rejected ----------------------------
@settings(max_examples=100)
@given(blank=_blank, decision=_p0_decisions, options=_options)
def test_property_6_blank_context_rejected(blank, decision, options) -> None:
    reg = build_registry()
    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "proj-A",
                "context": blank,
                "decision_to_make": decision,
                "options": options,
            },
        )
    )
    assert resp.get("error") == "INVALID_INPUT"


@settings(max_examples=100)
@given(context=_nonblank, blank=_blank, options=_options)
def test_property_6_blank_decision_rejected(context, blank, options) -> None:
    reg = build_registry()
    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "proj-A",
                "context": context,
                "decision_to_make": blank,
                "options": options,
            },
        )
    )
    assert resp.get("error") == "INVALID_INPUT"


# --- Property 7: P3/P4 never auto-decided -----------------------------------
@settings(max_examples=100)
@given(context=_nonblank, decision=_p34_decisions, options=_options)
def test_property_7_p3_p4_never_auto_decided(context, decision, options) -> None:
    """Even if the (fake) Supervisor suggests AUTO_DECIDE, P3/P4 must escalate."""
    # Supervisor scripted to AUTO_DECIDE — the guardrail must still escalate.
    reg = build_registry(triage=Triage.AUTO_DECIDE)
    # sanity: the decision really classifies P3/P4
    kind = _classify_action_kind(decision)
    action = Action(action_id="x", project_id="proj-A", kind=kind)
    assert classify_permission_level(action) in (PermissionLevel.P3, PermissionLevel.P4)

    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "proj-A",
                "context": context,
                "decision_to_make": decision,
                "options": options,
            },
        )
    )
    assert resp.get("auto_decided") is not True
    assert resp.get("escalated") is True


# --- PROJECT_NOT_FOUND example ----------------------------------------------
def test_project_not_found() -> None:
    reg = build_registry()
    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "does-not-exist",
                "context": "x",
                "decision_to_make": "read x",
                "options": ["A", "B"],
            },
        )
    )
    assert resp.get("error") == "PROJECT_NOT_FOUND"


# --- Decision-context passthrough (the A-mode "supervisor not blind" fix) ----
def test_rich_context_flows_to_supervisor() -> None:
    """Optional decision context (evidence/reversibility/...) reaches the Supervisor.

    Feature: aiviber-ide-decision-bridge — the supervisor must not be blind: when
    the IDE Agent supplies the rich DecisionRequest fields, they are threaded
    through to SupervisorRole.decide rather than stubbed to empty strings.
    """
    reg = build_registry(triage=Triage.AUTO_DECIDE)
    sup = reg.supervisor
    captured: dict = {}
    original_decide = sup.decide

    def decide_spy(dr, project, constitution):
        captured["dr"] = dr
        return original_decide(dr, project, constitution)

    sup.decide = decide_spy  # type: ignore[method-assign]

    handle_request_decision(
        reg,
        {
            "project_id": "proj-A",
            "context": "正在写实验章节",
            "decision_to_make": "read the baseline results",
            "options": ["保留 I3D 基线", "换成 VideoMAE 基线"],
            "completed": "已跑完 HMDB51 基线",
            "evidence_per_option": ["I3D 已复现且稳定", "VideoMAE 更强但未复现"],
            "cost_and_duration": "重跑约 2 GPU·天",
            "reversibility": "可逆，基线可随时切回",
            "main_uncertainty": "VideoMAE 复现风险",
            "recommended_choice": "暂保留 I3D",
            "if_postponed": "实验章节无法定稿",
        },
    )
    dr = captured["dr"]
    assert dr.completed == "已跑完 HMDB51 基线"
    assert dr.evidence_per_option["0"] == "I3D 已复现且稳定"
    assert dr.evidence_per_option["1"] == "VideoMAE 更强但未复现"
    assert dr.reversibility == "可逆，基线可随时切回"
    assert dr.cost_and_duration == "重跑约 2 GPU·天"
    assert dr.main_uncertainty == "VideoMAE 复现风险"
    assert dr.recommended_choice == "暂保留 I3D"
    assert dr.if_postponed == "实验章节无法定稿"


def test_thin_request_marks_missing_context_honestly() -> None:
    """A thin request (only the 4 required fields) marks soft fields as '未提供',
    never as an empty string that masquerades as 'known-empty'."""
    reg = build_registry(triage=Triage.AUTO_DECIDE)
    sup = reg.supervisor
    captured: dict = {}
    original_decide = sup.decide

    def decide_spy(dr, project, constitution):
        captured["dr"] = dr
        return original_decide(dr, project, constitution)

    sup.decide = decide_spy  # type: ignore[method-assign]

    handle_request_decision(
        reg,
        {
            "project_id": "proj-A",
            "context": "正在写实验章节",
            "decision_to_make": "read the baseline results",
            "options": ["A", "B"],
        },
    )
    dr = captured["dr"]
    assert dr.reversibility == "(IDE Agent 未提供)"
    assert dr.cost_and_duration == "(IDE Agent 未提供)"
    assert dr.evidence_per_option == {
        "0": "(IDE Agent 未提供)",
        "1": "(IDE Agent 未提供)",
    }
    # No soft field is ever a bare empty string.
    assert "" not in dr.evidence_per_option.values()
    assert dr.reversibility != ""
