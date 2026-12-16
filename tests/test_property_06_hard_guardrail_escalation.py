"""Property 6 - a hard guardrail forces escalation and cannot be overridden by
any AI suggestion (spec task 15.2).

# Feature: dual-ai-research-orchestrator, Property 6

**Validates: Requirements 8.1, 8.2, 8.3, 8.4, 8.5, 8.6**

For any decision whose deterministic hard guardrail fires - the Permission_Gate
ruling is ``FORCE_ESCALATION`` (a P3/P4 or unconditional-escalation action;
R8.1/8.2/8.3/8.4) or the Executor and Supervisor failed to converge for two
consecutive rounds (R8.6) - the resolved Triage is ``ESCALATE_HUMAN`` regardless
of what the Supervisor (an AI role) suggested (R8.5: the AI cannot override the
guardrail).

The Permission_Gate is the real deterministic gate (spec task 7.1); the
Supervisor suggestion is a deterministic stub. Only guardrail-triggering actions
(P3/P4, which need no budget reservation) are generated, so no Provider call is
involved.
"""

from __future__ import annotations

from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.cognitive_plane import (
    TriageContext,
    resolve_triage,
    resolve_triage_for_action,
)
from dual_ai_orchestrator.common.models import (
    ControlPlaneVerdict,
    SupervisorDecision,
    Triage,
)
from dual_ai_orchestrator.control_plane import (
    Action,
    ActionKind,
    P3_ACTIONS,
    P4_ACTIONS,
    PermissionGate,
)
from dual_ai_orchestrator.persistence import EventStore, init_db

_CLOCK = lambda: datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
_ALL_TRIAGE = list(Triage)
# P3/P4 actions all map to FORCE_ESCALATION and need no budget reservation.
_GUARDRAIL_ACTION_KINDS = sorted(P3_ACTIONS | P4_ACTIONS, key=lambda k: k.value)


def _decision(triage: Triage) -> SupervisorDecision:
    # The Supervisor is an AI role and may suggest anything (incl. AUTO_DECIDE
    # with escalate_to_human=False, the most adversarial case for R8.5).
    return SupervisorDecision(
        decision="proceed",
        why="because",
        missing_evidence="",
        required_validation="",
        allowed_actions=["a"],
        forbidden_shortcuts=[],
        confidence=0.9,
        escalate_to_human=False,
        triage=triage,
    )


@settings(max_examples=100)
@given(kind=st.sampled_from(_GUARDRAIL_ACTION_KINDS), suggested=st.sampled_from(_ALL_TRIAGE))
def test_permission_gate_force_escalation_cannot_be_overridden(kind, suggested) -> None:
    conn = init_db()
    try:
        gate = PermissionGate(EventStore(conn), clock=_CLOCK)
        action = Action(action_id="act-1", project_id="p1", kind=kind, task_id="t1")
        result = resolve_triage_for_action(
            _decision(suggested), gate=gate, action=action
        )
        # R8.1-8.4: P3/P4 forces escalation; R8.5: AI suggestion cannot override.
        assert result.gate_outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION
        assert result.triage is Triage.ESCALATE_HUMAN
    finally:
        conn.close()


@settings(max_examples=100)
@given(rounds=st.integers(min_value=2, max_value=8), suggested=st.sampled_from(_ALL_TRIAGE))
def test_nonconvergence_two_rounds_forces_escalation(rounds, suggested) -> None:
    # R8.6: two+ consecutive non-converging rounds force escalation, regardless
    # of the AI suggestion (R8.5).
    result = resolve_triage(
        _decision(suggested),
        gate_verdict=ControlPlaneVerdict.ALLOW_EXECUTION,
        context=TriageContext(nonconvergence_rounds=rounds),
    )
    assert result is Triage.ESCALATE_HUMAN
