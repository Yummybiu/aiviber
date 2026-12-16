"""Property 31 - at most one unresolved Incident per escalation_key (task 8.5).

# Feature: dual-ai-research-orchestrator, Property 31

Validates: Requirements 8.8, 8.9, 16.5, 16.7, 18.5, 18.6.

Across any interleaving of escalation triggers (with repeats of the same root
cause) and resolutions, the deduplicating funnel maintains: at most one
*unresolved* Incident exists per escalation_key at any time. A repeat trigger
while an Incident is open attaches to it (is_new False, an
INCIDENT_DUPLICATE_SUPPRESSED event) instead of creating a new one; only after
the open Incident emits INCIDENT_RESOLVED may the same key create a new one.

Pure deterministic control-plane logic; no AI judgement involved.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import CheckpointRef, EventType, TaskState
from dual_ai_orchestrator.control_plane import (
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

# A small pool of root causes so triggers collide on the same escalation_key.
_CAUSE_POOL = ["balance_exhausted", "auth_failure", "disk_full"]


def _ctx(cause: str, seq: int) -> EscalationContext:
    return EscalationContext(
        project_id="p1",
        task_id="t1",
        failure_category=cause,
        what_happened=f"trigger #{seq} for {cause}",  # transient detail varies
        what_completed="cycles persisted",
        irreversible_occurred=False,
        system_status="escalating",
        suggested_human_action="await human",
        safe_resume_point=CheckpointRef(checkpoint_id="ckpt-1", session_id="s1", cycle_seq=1),
        escalation_category=EscalationCategory.OPERATIONAL_FAULT,
        cause_signature=cause,
        option_set=IncidentOptionSet.MVP,
        current_task_state=TaskState.RUNNING,
    )


def _unresolved_by_key(conn) -> dict[str, set[str]]:
    """Map each escalation_key to the set of its currently-unresolved incident ids."""
    entries = LedgerProjection(conn).project(LedgerType.INCIDENT)
    created: dict[str, str] = {}  # incident_id -> escalation_key
    resolved: set[str] = set()
    for e in entries:
        iid = e.payload.get("incident_id")
        if not isinstance(iid, str):
            continue
        if e.event_type == EventType.INCIDENT_CREATED:
            created[iid] = e.payload.get("escalation_key")
        elif e.event_type == EventType.INCIDENT_RESOLVED:
            resolved.add(iid)
    by_key: dict[str, set[str]] = {}
    for iid, key in created.items():
        if iid not in resolved:
            by_key.setdefault(key, set()).add(iid)
    return by_key


# Operation = (cause_index, resolve_open_first)
_OPS = st.lists(
    st.tuples(st.integers(min_value=0, max_value=len(_CAUSE_POOL) - 1), st.booleans()),
    min_size=1,
    max_size=25,
)


@settings(max_examples=100)
@given(ops=_OPS)
def test_at_most_one_unresolved_incident_per_key(ops: list[tuple[int, bool]]) -> None:
    conn = init_db(":memory:")
    try:
        gateway = EscalationGateway(EventStore(conn))
        open_by_key: dict[str, str] = {}  # escalation_key -> open incident_id (model)
        ts = _BASE_TS

        for seq, (cause_idx, resolve_first) in enumerate(ops):
            cause = _CAUSE_POOL[cause_idx]
            ctx = _ctx(cause, seq)
            key = gateway.derive_escalation_key(ctx)

            # Optionally resolve the currently-open incident for this key first.
            if resolve_first and key in open_by_key:
                ts += timedelta(seconds=1)
                gateway.resolve_incident(open_by_key[key], created_at=ts)
                del open_by_key[key]

            ts += timedelta(seconds=1)
            outcome = gateway.escalate_deduplicated(ctx, created_at=ts)
            assert outcome.escalation_key == key

            if key in open_by_key:
                # An Incident was already open for this key -> must be a dedup.
                assert outcome.is_new is False
                assert outcome.incident_id == open_by_key[key]
                assert outcome.event.event_type is EventType.INCIDENT_DUPLICATE_SUPPRESSED
            else:
                # No open Incident for this key -> a fresh one is created.
                assert outcome.is_new is True
                assert outcome.event.event_type is EventType.INCIDENT_CREATED
                open_by_key[key] = outcome.incident_id

            # Invariant (R16.7 / R18.6): at most one unresolved Incident per key.
            by_key = _unresolved_by_key(conn)
            for k, ids in by_key.items():
                assert len(ids) <= 1, f"key {k!r} has {len(ids)} unresolved incidents"
            # The persisted view agrees with our model of which keys are open.
            assert set(by_key) == set(open_by_key)
    finally:
        conn.close()
