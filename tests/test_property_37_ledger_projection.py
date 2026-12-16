# Feature: dual-ai-research-orchestrator, Property 37
"""Property 37: four-ledger projection correctness.

Validates: Requirements 33.4, 19.8, 19.1

Strategy: append a random event stream, then assert that every one of the four
read-only Ledger projections (Decision / Experiment / Incident / Cost) equals
the reference result obtained by filtering the whole stream by that ledger's
``event_type`` set (R33.4), and that each projected entry is traceable back to
its underlying immutable Event (R19.8 / R19.1).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

from hypothesis import given
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import Event, EventType
from dual_ai_orchestrator.common.testing import COMMON_SETTINGS
from dual_ai_orchestrator.persistence import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.persistence.ledger_projection import (
    LEDGER_EVENT_TYPES,
    LedgerProjection,
    LedgerType,
)

_BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)
_ACTOR_TYPES = ["executor", "supervisor", "verifier", "control_plane", "human"]


@st.composite
def _event_kwargs(draw: st.DrawFn) -> dict:
    return dict(
        project_id=draw(st.sampled_from(["pA", "pB"])),
        task_id=draw(st.one_of(st.none(), st.sampled_from(["t1", "t2"]))),
        event_type=draw(st.sampled_from(list(EventType))),
        payload_json=draw(
            st.dictionaries(
                st.text(min_size=1, max_size=4),
                st.integers(min_value=-20, max_value=20),
                max_size=2,
            )
        ),
        actor_type=draw(st.sampled_from(_ACTOR_TYPES)),
        actor_id=draw(st.sampled_from(["a", "b", "cp"])),
        constitution_version=draw(st.integers(min_value=1, max_value=4)),
        correlation_id=draw(st.sampled_from(["c1", "c2"])),
    )


@COMMON_SETTINGS
@given(event_specs=st.lists(_event_kwargs(), min_size=1, max_size=20))
def test_each_ledger_equals_reference_filter_and_is_traceable(
    event_specs: list[dict],
) -> None:
    conn: sqlite3.Connection = init_db(":memory:")
    try:
        store = EventStore(conn)
        by_type: dict[EventType, set[str]] = {}
        for i, spec in enumerate(event_specs):
            event = Event(
                event_id=f"e{i}",
                created_at=_BASE + timedelta(seconds=i),
                causation_id=None,
                **spec,
            )
            store.append(event)
            by_type.setdefault(event.event_type, set()).add(event.event_id)

        projection = LedgerProjection(conn)
        for ledger_type in LedgerType:
            entries = projection.project(ledger_type)

            # 1. Projection == reference filter by the ledger's event_type set.
            projected_ids = {e.event_id for e in entries}
            reference_ids: set[str] = set()
            for event_type in LEDGER_EVENT_TYPES[ledger_type]:
                reference_ids |= by_type.get(event_type, set())
            assert projected_ids == reference_ids

            for entry in entries:
                # 2. Every entry's event_type genuinely belongs to this ledger.
                assert entry.event_type in LEDGER_EVENT_TYPES[ledger_type]
                # 3. Every entry is traceable to its underlying source Event.
                source = projection.source_event(entry)
                assert source is not None
                assert source.event_id == entry.event_id
                assert source.event_type is entry.event_type
    finally:
        conn.close()
