"""Unit tests for the unified deduplicating escalation path (spec task 8.3).

Covers, against a real on-disk SQLite database:

* :meth:`EscalationGateway.derive_escalation_key` derives the four-segment key
  ``hash(project_id + task_id + escalation_category + cause_signature)`` (R8.9),
  stable across retries of the same root cause and distinct for different
  project / task / category / cause;
* :meth:`EscalationGateway.escalate_deduplicated` produces exactly one
  ``INCIDENT_CREATED`` per escalation and moves the task into its paused state
  (R8.8 - ``PAUSED_NEEDS_HUMAN`` / ``PAUSED_AMBIGUOUS_OUTCOME``);
* the de-duplication invariant (R16.7 / R18.6): at most one unresolved Incident
  per ``escalation_key``; repeats attach to the existing Incident (an
  ``INCIDENT_DUPLICATE_SUPPRESSED`` event, incrementing the duplicate count)
  rather than creating a new one; only after ``INCIDENT_RESOLVED`` may the same
  key create a new Incident;
* :class:`GatewayEscalationHook` routes recovery/cost/outbox escalations through
  the single deduplicating funnel.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from dual_ai_orchestrator.common.models import CheckpointRef, EventType, TaskState
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationCategory,
    EscalationContext,
    EscalationGateway,
    GatewayEscalationHook,
    IncidentOptionSet,
    compute_escalation_key,
)
from dual_ai_orchestrator.persistence import (
    EventStore,
    LedgerProjection,
    LedgerType,
    init_db,
)

_BASE_TS = datetime(2024, 7, 1, 8, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def gateway(db: sqlite3.Connection) -> EscalationGateway:
    return EscalationGateway(EventStore(db))


def _ckpt() -> CheckpointRef:
    return CheckpointRef(checkpoint_id="ckpt-1", session_id="s1", cycle_seq=3)


def _ctx(**overrides) -> EscalationContext:
    base = dict(
        project_id="p1",
        task_id="t1",
        failure_category="balance_exhausted",
        what_happened="API balance ran out mid-cycle",
        what_completed="cycles 0-2 persisted",
        irreversible_occurred=False,
        system_status="escalating",
        suggested_human_action="top up balance then resume",
        safe_resume_point=_ckpt(),
        escalation_category=EscalationCategory.BUDGET_HARD_STOP,
        cause_signature="balance_exhausted",
        option_set=IncidentOptionSet.MVP,
    )
    base.update(overrides)
    return EscalationContext(**base)


def _incident_entries(db: sqlite3.Connection, **filters):
    return LedgerProjection(db).project(LedgerType.INCIDENT, **filters)


# --- derive_escalation_key (R8.9) -------------------------------------------
def test_key_is_deterministic_four_segment_hash(gateway: EscalationGateway) -> None:
    ctx = _ctx()
    key = gateway.derive_escalation_key(ctx)
    assert key == compute_escalation_key(
        "p1", "t1", EscalationCategory.BUDGET_HARD_STOP, "balance_exhausted"
    )
    # Pure function of the four segments.
    assert key == gateway.derive_escalation_key(_ctx())


def test_key_stable_across_retries_of_same_cause(gateway: EscalationGateway) -> None:
    # Same root cause, different transient detail / timestamp / state.
    a = gateway.derive_escalation_key(
        _ctx(what_happened="attempt 1 failed at 08:00", current_task_state=TaskState.RUNNING)
    )
    b = gateway.derive_escalation_key(
        _ctx(what_happened="attempt 7 failed at 09:33", current_task_state=TaskState.RECOVERING)
    )
    assert a == b


def test_key_distinguishes_category_cause_task_project(
    gateway: EscalationGateway,
) -> None:
    base = gateway.derive_escalation_key(_ctx())
    assert base != gateway.derive_escalation_key(_ctx(task_id="t2"))
    assert base != gateway.derive_escalation_key(_ctx(project_id="p2"))
    assert base != gateway.derive_escalation_key(
        _ctx(escalation_category=EscalationCategory.OPERATIONAL_FAULT)
    )
    assert base != gateway.derive_escalation_key(_ctx(cause_signature="disk_full"))


def test_derive_key_requires_dedup_inputs(gateway: EscalationGateway) -> None:
    with pytest.raises(ValueError):
        gateway.derive_escalation_key(_ctx(escalation_category=None))
    with pytest.raises(ValueError):
        gateway.derive_escalation_key(_ctx(cause_signature=""))


# --- escalate_deduplicated: new incident (R8.8) -----------------------------
def test_first_escalation_creates_exactly_one_incident(
    gateway: EscalationGateway, db: sqlite3.Connection
) -> None:
    outcome = gateway.escalate_deduplicated(_ctx(), created_at=_BASE_TS)

    assert outcome.is_new is True
    assert outcome.duplicate_count == 0
    assert outcome.event.event_type == EventType.INCIDENT_CREATED
    assert outcome.target_state == TaskState.PAUSED_NEEDS_HUMAN
    assert outcome.transition_applied is True  # RUNNING --L3_FAULT--> PAUSED_NEEDS_HUMAN

    created = [
        e for e in _incident_entries(db)
        if e.event_type == EventType.INCIDENT_CREATED
    ]
    assert len(created) == 1
    assert created[0].payload["escalation_key"] == outcome.escalation_key
    assert created[0].payload["target_state"] == "PAUSED_NEEDS_HUMAN"


def test_ambiguous_outcome_pauses_into_ambiguous_state(
    gateway: EscalationGateway,
) -> None:
    outcome = gateway.escalate_deduplicated(
        _ctx(
            escalation_category=EscalationCategory.AMBIGUOUS_OUTCOME,
            cause_signature="email:user@example.com:abc123",
            current_task_state=TaskState.RUNNING,
        )
    )
    assert outcome.target_state == TaskState.PAUSED_AMBIGUOUS_OUTCOME
    assert outcome.transition_applied is True  # RUNNING --AMBIGUOUS_OUTCOME--> paused


def test_new_incident_options_match_selected_set(gateway: EscalationGateway) -> None:
    outcome = gateway.escalate_deduplicated(_ctx(option_set=IncidentOptionSet.MVP))
    assert outcome.incident_package.options == [
        "RESUME",
        "USE_BACKUP_MODEL",
        "PAUSE",
        "ABORT_TASK",
    ]


# --- de-duplication invariant (R16.7 / R18.6) -------------------------------
def test_repeat_same_key_attaches_to_existing_incident(
    gateway: EscalationGateway, db: sqlite3.Connection
) -> None:
    first = gateway.escalate_deduplicated(_ctx(), created_at=_BASE_TS)
    second = gateway.escalate_deduplicated(
        _ctx(what_happened="retry still failing"),
        created_at=_BASE_TS + timedelta(seconds=30),
    )
    third = gateway.escalate_deduplicated(
        _ctx(what_happened="retry still failing again"),
        created_at=_BASE_TS + timedelta(seconds=60),
    )

    # No new Incident: same incident id, not new, incrementing duplicate count.
    assert second.is_new is False
    assert third.is_new is False
    assert second.incident_id == first.incident_id == third.incident_id
    assert second.duplicate_count == 1
    assert third.duplicate_count == 2
    assert second.event.event_type == EventType.INCIDENT_DUPLICATE_SUPPRESSED
    assert second.event.causation_id == first.event.event_id

    # Exactly one INCIDENT_CREATED ever, plus two suppression events.
    entries = _incident_entries(db)
    created = [e for e in entries if e.event_type == EventType.INCIDENT_CREATED]
    suppressed = [
        e for e in entries
        if e.event_type == EventType.INCIDENT_DUPLICATE_SUPPRESSED
    ]
    assert len(created) == 1
    assert len(suppressed) == 2


def test_duplicate_returns_existing_package(gateway: EscalationGateway) -> None:
    first = gateway.escalate_deduplicated(_ctx(), created_at=_BASE_TS)
    dup = gateway.escalate_deduplicated(
        _ctx(what_happened="different transient text"),
        created_at=_BASE_TS + timedelta(seconds=5),
    )
    # The human still sees the original Incident_Package.
    assert dup.incident_package.incident_id == first.incident_package.incident_id


def test_different_key_creates_separate_incident(
    gateway: EscalationGateway, db: sqlite3.Connection
) -> None:
    a = gateway.escalate_deduplicated(_ctx(), created_at=_BASE_TS)
    b = gateway.escalate_deduplicated(
        _ctx(
            escalation_category=EscalationCategory.OPERATIONAL_FAULT,
            cause_signature="auth_failure",
        ),
        created_at=_BASE_TS + timedelta(seconds=10),
    )
    assert a.is_new is True
    assert b.is_new is True
    assert a.incident_id != b.incident_id
    assert a.escalation_key != b.escalation_key

    created = [
        e for e in _incident_entries(db)
        if e.event_type == EventType.INCIDENT_CREATED
    ]
    assert len(created) == 2


# --- resolution re-opens the key (R16.7) ------------------------------------
def test_same_key_can_create_new_incident_after_resolution(
    gateway: EscalationGateway, db: sqlite3.Connection
) -> None:
    first = gateway.escalate_deduplicated(_ctx(), created_at=_BASE_TS)
    resolved = gateway.resolve_incident(
        first.incident_id,
        resolution="balance topped up",
        created_at=_BASE_TS + timedelta(seconds=20),
    )
    assert resolved.event_type == EventType.INCIDENT_RESOLVED
    assert resolved.payload_json["escalation_key"] == first.escalation_key

    # Same key escalates again -> a brand-new Incident is allowed now.
    second = gateway.escalate_deduplicated(
        _ctx(), created_at=_BASE_TS + timedelta(seconds=40)
    )
    assert second.is_new is True
    assert second.incident_id != first.incident_id
    assert second.escalation_key == first.escalation_key

    created = [
        e for e in _incident_entries(db)
        if e.event_type == EventType.INCIDENT_CREATED
    ]
    assert len(created) == 2


def test_resolve_unknown_incident_raises(gateway: EscalationGateway) -> None:
    with pytest.raises(LookupError):
        gateway.resolve_incident("does-not-exist")


# --- notify_human (R16.2 / R25.4) -------------------------------------------
def test_notify_human_returns_four_options(gateway: EscalationGateway) -> None:
    outcome = gateway.escalate_deduplicated(_ctx(option_set=IncidentOptionSet.MVP))
    options = gateway.notify_human(outcome.incident_package)
    assert options == ["RESUME", "USE_BACKUP_MODEL", "PAUSE", "ABORT_TASK"]


# --- GatewayEscalationHook (recovery/cost/outbox integration point) ---------
def test_gateway_escalation_hook_funnels_and_dedups(
    gateway: EscalationGateway, db: sqlite3.Connection
) -> None:
    def context_factory(request, reason: str) -> EscalationContext:
        # request is an opaque (task_id, cause) tuple in this test.
        task_id, cause = request
        return _ctx(
            task_id=task_id,
            cause_signature=cause,
            escalation_category=EscalationCategory.OPERATIONAL_FAULT,
            what_happened=reason,
        )

    hook = GatewayEscalationHook(gateway=gateway, context_factory=context_factory)

    ref1 = hook(("tX", "auth_failure"), "auth failed")
    ref2 = hook(("tX", "auth_failure"), "auth failed again")

    # Same cause -> same Incident reference (deduplicated), one INCIDENT_CREATED.
    assert ref1 == ref2
    assert hook.outcomes[0].is_new is True
    assert hook.outcomes[1].is_new is False
    created = [
        e for e in _incident_entries(db, task_id="tX")
        if e.event_type == EventType.INCIDENT_CREATED
    ]
    assert len(created) == 1
