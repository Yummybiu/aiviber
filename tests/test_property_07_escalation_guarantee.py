"""Property 7 - every escalation yields one Incident and a paused task (task 8.4).

# Feature: dual-ai-research-orchestrator, Property 7

Validates: Requirements 8.7, 8.8, 7.5, 4.5, 11.7, 11.9, 18.4, 25.4, 31.5, 31.6.

Any escalation trigger routed through the unified Escalation_Gateway funnel
produces *exactly one* Incident_Package (one INCIDENT_CREATED event) and moves
the relevant task into a paused state - PAUSED_NEEDS_HUMAN for every category
except an ambiguous outcome, which pauses into PAUSED_AMBIGUOUS_OUTCOME
(R11.9 / R26.6). The paused target state matches the deterministic category map.

Pure deterministic control-plane logic; no AI judgement involved.
"""

from __future__ import annotations

from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import CheckpointRef, EventType, TaskState
from dual_ai_orchestrator.control_plane import (
    ESCALATION_TARGET_STATE,
    EscalationCategory,
    EscalationContext,
    EscalationGateway,
    IncidentOptionSet,
)
from dual_ai_orchestrator.persistence import (
    EventStore,
    LedgerProjection,
    LedgerType,
    init_db,
)

_BASE_TS = datetime(2024, 7, 1, 8, 0, 0, tzinfo=timezone.utc)

_PAUSED_STATES = {TaskState.PAUSED_NEEDS_HUMAN, TaskState.PAUSED_AMBIGUOUS_OUTCOME}


@st.composite
def trigger_contexts(draw: st.DrawFn) -> EscalationContext:
    category = draw(st.sampled_from(list(EscalationCategory)))
    return EscalationContext(
        project_id=draw(st.text(min_size=1, max_size=5).filter(str.strip)) or "p",
        task_id=draw(st.text(min_size=1, max_size=5).filter(str.strip)) or "t",
        failure_category=draw(st.text(min_size=1, max_size=16)),
        what_happened=draw(st.text(max_size=30)),
        what_completed=draw(st.text(max_size=30)),
        irreversible_occurred=draw(st.booleans()),
        provider_side_uncertainty=draw(st.booleans()),
        system_status="escalating",
        suggested_human_action="await human",
        safe_resume_point=CheckpointRef(
            checkpoint_id="ckpt-1", session_id="s1", cycle_seq=draw(st.integers(0, 20))
        ),
        escalation_category=category,
        cause_signature=draw(st.text(min_size=1, max_size=20)),
        option_set=draw(st.sampled_from(list(IncidentOptionSet))),
        current_task_state=TaskState.RUNNING,
    )


@settings(max_examples=100)
@given(ctx=trigger_contexts())
def test_single_trigger_creates_one_incident_and_pauses_task(
    ctx: EscalationContext,
) -> None:
    conn = init_db(":memory:")
    try:
        gateway = EscalationGateway(EventStore(conn))
        outcome = gateway.escalate_deduplicated(ctx, created_at=_BASE_TS)

        # R8.7: exactly one new Incident_Package, one INCIDENT_CREATED event.
        assert outcome.is_new is True
        assert outcome.duplicate_count == 0
        assert outcome.event.event_type is EventType.INCIDENT_CREATED

        entries = LedgerProjection(conn).project(
            LedgerType.INCIDENT, project_id=ctx.project_id, task_id=ctx.task_id
        )
        created = [e for e in entries if e.event_type == EventType.INCIDENT_CREATED]
        assert len(created) == 1

        # R8.8 / R11.7 / R11.9: the task is moved into a paused state matching
        # the deterministic category map (ambiguous -> PAUSED_AMBIGUOUS_OUTCOME).
        assert outcome.target_state in _PAUSED_STATES
        assert outcome.target_state is ESCALATION_TARGET_STATE[ctx.escalation_category]
        assert outcome.transition_applied is True  # RUNNING -> paused edge applied

        # The Incident_Package is complete (four one-click options - R25.4).
        assert len(outcome.incident_package.options) == 4
    finally:
        conn.close()
