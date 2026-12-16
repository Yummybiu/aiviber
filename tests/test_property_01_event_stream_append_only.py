# Feature: dual-ai-research-orchestrator, Property 1
"""Property 1: the unified event stream is append-only and cannot be silently
rewritten; corrections are *only* appended as new ``CORRECTION_APPENDED`` events,
and the four Ledger projections can be rebuilt purely from the event stream.

Validates: Requirements 33.1, 33.3, 19.6, 19.2, 19.3, 19.4, 19.5

Strategy: drive a real on-disk-equivalent (in-memory) SQLite event stream with a
random sequence of appends interleaved with corrections targeting earlier
events, then assert the load-bearing invariants:

* every originally-appended Event is byte-for-byte unchanged afterwards (R33.3 /
  R19.6 - history is never mutated or deleted);
* every correction surfaces as a ``CORRECTION_APPENDED`` event referencing its
  target via ``causation_id`` + ``payload['target_event_id']`` (R33.3);
* raw ``UPDATE`` / ``DELETE`` against the stream are rejected by the append-only
  triggers (R33.3);
* each Ledger projection equals the reference filter of the *whole* stream by
  that ledger's ``event_type`` set - i.e. the ledgers are rebuildable from the
  events alone (R33.1 / R19.2-19.5).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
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
# Exclude CORRECTION_APPENDED from generated originals so corrections are the
# only source of that event type (keeps the correction-count assertion exact).
_ORIGINAL_EVENT_TYPES = [
    et for et in EventType if et is not EventType.CORRECTION_APPENDED
]


@st.composite
def _event_kwargs(draw: st.DrawFn) -> dict:
    """Random Event payload (event_id / created_at assigned by the test)."""
    return dict(
        project_id=draw(st.sampled_from(["pA", "pB", "pC"])),
        task_id=draw(st.one_of(st.none(), st.sampled_from(["t1", "t2", "t3"]))),
        event_type=draw(st.sampled_from(_ORIGINAL_EVENT_TYPES)),
        payload_json=draw(
            st.dictionaries(
                st.text(min_size=1, max_size=4),
                st.integers(min_value=-50, max_value=50),
                max_size=3,
            )
        ),
        actor_type=draw(st.sampled_from(_ACTOR_TYPES)),
        actor_id=draw(st.sampled_from(["a", "b", "cp", "human-1"])),
        constitution_version=draw(st.integers(min_value=1, max_value=5)),
        correlation_id=draw(st.sampled_from(["c1", "c2", "c3"])),
    )


@COMMON_SETTINGS
@given(
    event_specs=st.lists(_event_kwargs(), min_size=1, max_size=12),
    correction_targets=st.lists(st.integers(min_value=0), max_size=8),
)
def test_event_stream_is_append_only_and_ledgers_rebuildable(
    event_specs: list[dict], correction_targets: list[int]
) -> None:
    conn: sqlite3.Connection = init_db(":memory:")
    try:
        store = EventStore(conn)

        # --- append originals, snapshotting each immutable record ----------
        originals: dict[str, Event] = {}
        for i, spec in enumerate(event_specs):
            event = Event(
                event_id=f"e{i}",
                created_at=_BASE + timedelta(seconds=i),
                causation_id=None,
                **spec,
            )
            store.append(event)
            originals[event.event_id] = event

        # --- append corrections, each targeting an existing event ----------
        n = len(event_specs)
        correction_ids: list[str] = []
        for raw_idx in correction_targets:
            target_id = f"e{raw_idx % n}"
            corr = store.append_correction(target_id, {"reason": "fix", "i": raw_idx})
            correction_ids.append(corr.event_id)

            # R33.3: a correction is a brand-new CORRECTION_APPENDED event that
            # references its target; it never overwrites the original.
            assert corr.event_type is EventType.CORRECTION_APPENDED
            assert corr.event_id != target_id
            assert corr.payload_json["target_event_id"] == target_id
            assert corr.causation_id == target_id

        # --- history is unchanged (R33.3 / R19.6) --------------------------
        for event_id, original in originals.items():
            assert store.get(event_id) == original

        # --- raw rewrite attempts are rejected by the append-only triggers -
        first_id = "e0"
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(
                "UPDATE events SET payload_json = '{}' WHERE event_id = ?",
                (first_id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM events WHERE event_id = ?", (first_id,))
        assert store.get(first_id) == originals[first_id]

        # exactly one CORRECTION_APPENDED per requested correction.
        all_events = store.query()
        appended_corrections = [
            e for e in all_events if e.event_type is EventType.CORRECTION_APPENDED
        ]
        assert len(appended_corrections) == len(correction_targets)

        # --- four Ledger projections are rebuildable from the stream -------
        projection = LedgerProjection(conn)
        for ledger_type in LedgerType:
            projected_ids = {e.event_id for e in projection.project(ledger_type)}
            reference_ids = {
                e.event_id
                for e in all_events
                if e.event_type in LEDGER_EVENT_TYPES[ledger_type]
            }
            assert projected_ids == reference_ids
    finally:
        conn.close()
