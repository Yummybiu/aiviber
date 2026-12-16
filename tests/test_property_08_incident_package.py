"""Property 8 - Incident_Package completeness & honest irreversibility (task 8.2).

# Feature: dual-ai-research-orchestrator, Property 8

Validates: Requirements 16.1, 16.2, 16.5, 16.6, 25.4.

For any escalation context, the Escalation_Gateway builds an Incident_Package
that carries every mandated fixed field, offers exactly the four one-click
options of the selected option set (R16.2 default / R25.4 MVP), faithfully
reflects ``irreversible_occurred`` (R16.6) and the provider-side uncertainty
boundary (R26.9), and records exactly one INCIDENT_CREATED event that projects
into the read-only incident_ledger (R16.5).

Pure deterministic control-plane logic; no AI judgement involved.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import CheckpointRef, EventType
from dual_ai_orchestrator.control_plane import (
    DEFAULT_INCIDENT_OPTIONS,
    EscalationContext,
    EscalationGateway,
    IncidentOptionSet,
    MVP_INCIDENT_OPTIONS,
)
from dual_ai_orchestrator.persistence import (
    EventStore,
    LedgerProjection,
    LedgerType,
    init_db,
)

_BASE_TS = datetime(2024, 7, 1, 8, 0, 0, tzinfo=timezone.utc)

_REQUIRED_PACKAGE_FIELDS = (
    "incident_id",
    "project",
    "current_task",
    "failure_category",
    "what_happened",
    "what_completed",
    "irreversible_occurred",
    "provider_side_uncertainty",
    "system_status",
    "suggested_human_action",
    "safe_resume_point",
    "options",
)

_OPTIONS_FOR = {
    IncidentOptionSet.DEFAULT: list(DEFAULT_INCIDENT_OPTIONS),
    IncidentOptionSet.MVP: list(MVP_INCIDENT_OPTIONS),
}


@st.composite
def contexts(draw: st.DrawFn) -> EscalationContext:
    return EscalationContext(
        project_id=draw(st.text(min_size=1, max_size=6).filter(str.strip)) or "p",
        task_id=draw(st.text(min_size=1, max_size=6).filter(str.strip)) or "t",
        failure_category=draw(st.text(min_size=1, max_size=20)),
        what_happened=draw(st.text(max_size=40)),
        what_completed=draw(st.text(max_size=40)),
        irreversible_occurred=draw(st.booleans()),
        provider_side_uncertainty=draw(st.booleans()),
        system_status=draw(st.text(max_size=20)),
        suggested_human_action=draw(st.text(max_size=20)),
        safe_resume_point=CheckpointRef(
            checkpoint_id="ckpt-1", session_id="s1", cycle_seq=draw(st.integers(0, 50))
        ),
        option_set=draw(st.sampled_from(list(IncidentOptionSet))),
        constitution_version=1,
    )


@settings(max_examples=100)
@given(ctx=contexts())
def test_incident_package_complete_and_truthful(ctx: EscalationContext) -> None:
    conn = init_db(":memory:")
    try:
        gateway = EscalationGateway(EventStore(conn))
        pkg, event = gateway.create_incident(ctx, created_at=_BASE_TS)

        # R16.1: every fixed field present and non-empty for identifiers.
        dumped = pkg.model_dump()
        for field in _REQUIRED_PACKAGE_FIELDS:
            assert field in dumped
        assert pkg.incident_id
        assert pkg.project == ctx.project_id
        assert pkg.current_task == ctx.task_id

        # R16.2 / 25.4: exactly the four one-click options of the selected set.
        assert pkg.options == _OPTIONS_FOR[ctx.option_set]
        assert len(pkg.options) == 4

        # R16.6 / R26.9: irreversibility & provider-side uncertainty faithfully
        # reflected (never silently inferred away).
        assert pkg.irreversible_occurred == ctx.irreversible_occurred
        assert pkg.provider_side_uncertainty == ctx.provider_side_uncertainty

        # R16.5: exactly one INCIDENT_CREATED event into the incident_ledger.
        assert event.event_type is EventType.INCIDENT_CREATED
        entries = LedgerProjection(conn).project(
            LedgerType.INCIDENT, project_id=ctx.project_id, task_id=ctx.task_id
        )
        created = [e for e in entries if e.event_type == EventType.INCIDENT_CREATED]
        assert len(created) == 1
        # The ledger faithfully reflects the package the human was sent.
        reflected = created[0].payload["incident_package"]
        assert reflected["irreversible_occurred"] == ctx.irreversible_occurred
        assert reflected["options"] == _OPTIONS_FOR[ctx.option_set]
    finally:
        conn.close()
