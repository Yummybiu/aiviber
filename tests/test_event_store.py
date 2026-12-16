"""Unit tests for the append-only :class:`EventStore` (spec task 2.2).

Covers, against a real on-disk SQLite database:

* :meth:`EventStore.append` persists an Event with every provenance field
  intact and round-trips it back (R33.1);
* :meth:`EventStore.append_correction` appends a ``CORRECTION_APPENDED`` event
  referencing the target while leaving the original record byte-for-byte
  unchanged (R33.3 / R19.6);
* attempts to rewrite history are blocked by the append-only triggers
  (IntegrityError, R33.3);
* a failed append leaves no partial state and surfaces an
  :class:`EventWriteError` (R33.7).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import Event, EventType
from dual_ai_orchestrator.persistence import EventStore, EventWriteError, init_db


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def store(db: sqlite3.Connection) -> EventStore:
    return EventStore(db)


def _make_event(event_id: str = "e1", **overrides) -> Event:
    base = dict(
        event_id=event_id,
        project_id="p1",
        task_id="t1",
        event_type=EventType.DECISION_REQUESTED,
        payload_json={"decision": "use_baseline_x", "n": 3},
        created_at=datetime(2024, 1, 1, 12, 30, 0, 123000, tzinfo=timezone.utc),
        actor_type="executor",
        actor_id="model-a",
        constitution_version=2,
        correlation_id="corr-1",
        causation_id=None,
    )
    base.update(overrides)
    return Event(**base)


# --- append -----------------------------------------------------------------
def test_append_persists_event_with_all_fields(store: EventStore) -> None:
    event = _make_event()
    returned = store.append(event)
    assert returned == event

    fetched = store.get("e1")
    assert fetched is not None
    assert fetched.event_id == "e1"
    assert fetched.project_id == "p1"
    assert fetched.task_id == "t1"
    assert fetched.event_type == EventType.DECISION_REQUESTED
    assert fetched.payload_json == {"decision": "use_baseline_x", "n": 3}
    assert fetched.created_at == event.created_at
    assert fetched.actor_type == "executor"
    assert fetched.actor_id == "model-a"
    assert fetched.constitution_version == 2
    assert fetched.correlation_id == "corr-1"
    assert fetched.causation_id is None


def test_append_persists_causation_and_null_task(store: EventStore) -> None:
    event = _make_event(
        event_id="e-root", task_id=None, causation_id="e-prev"
    )
    store.append(event)
    fetched = store.get("e-root")
    assert fetched is not None
    assert fetched.task_id is None
    assert fetched.causation_id == "e-prev"


def test_append_lands_in_row(store: EventStore, db: sqlite3.Connection) -> None:
    store.append(_make_event())
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1


# --- append_correction ------------------------------------------------------
def test_append_correction_creates_correction_appended(store: EventStore) -> None:
    original = _make_event(event_id="orig")
    store.append(original)

    correction = store.append_correction(
        "orig", {"reason": "typo", "field": "decision", "to": "use_baseline_y"}
    )

    assert correction.event_type == EventType.CORRECTION_APPENDED
    assert correction.event_id != "orig"
    assert correction.payload_json["target_event_id"] == "orig"
    assert correction.payload_json["correction"]["to"] == "use_baseline_y"
    # Inherits provenance from the target and links back via causation_id.
    assert correction.project_id == original.project_id
    assert correction.constitution_version == original.constitution_version
    assert correction.correlation_id == original.correlation_id
    assert correction.causation_id == "orig"


def test_append_correction_leaves_original_unchanged(store: EventStore) -> None:
    original = _make_event(event_id="orig")
    store.append(original)

    store.append_correction("orig", {"reason": "fix"})

    refetched = store.get("orig")
    assert refetched == original  # byte-for-byte unchanged (R33.3)


def test_append_correction_surfaces_in_decision_ledger(
    store: EventStore, db: sqlite3.Connection
) -> None:
    # CORRECTION_APPENDED is part of the decision_ledger projection.
    store.append(_make_event(event_id="orig"))
    store.append_correction("orig", {"reason": "fix"})
    rows = db.execute(
        "SELECT event_id FROM decision_ledger WHERE event_id != 'orig'"
    ).fetchall()
    assert len(rows) == 1


def test_append_correction_missing_target_raises(store: EventStore) -> None:
    with pytest.raises(LookupError):
        store.append_correction("does-not-exist", {"reason": "fix"})


# --- history is immutable (R33.3) -------------------------------------------
def test_history_update_blocked_by_trigger(
    store: EventStore, db: sqlite3.Connection
) -> None:
    store.append(_make_event(event_id="orig"))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.execute("UPDATE events SET payload_json = '{}' WHERE event_id = 'orig'")
    # Unchanged.
    assert store.get("orig").payload_json == {"decision": "use_baseline_x", "n": 3}


def test_history_delete_blocked_by_trigger(
    store: EventStore, db: sqlite3.Connection
) -> None:
    store.append(_make_event(event_id="orig"))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.execute("DELETE FROM events WHERE event_id = 'orig'")
    assert store.get("orig") is not None


# --- write-failure path leaves no partial state (R33.7) ---------------------
def test_failed_append_leaves_no_partial_state(store: EventStore) -> None:
    first = _make_event(event_id="dup")
    store.append(first)

    # A second append reusing the same event_id violates the PRIMARY KEY.
    clashing = _make_event(
        event_id="dup", payload_json={"should": "not_persist"}, actor_id="other"
    )
    with pytest.raises(EventWriteError):
        store.append(clashing)

    # Exactly one event remains, and it is the original (no partial overwrite).
    fetched = store.get("dup")
    assert fetched == first
    assert fetched.payload_json == {"decision": "use_baseline_x", "n": 3}


def test_failed_append_does_not_block_subsequent_writes(store: EventStore) -> None:
    store.append(_make_event(event_id="dup"))
    with pytest.raises(EventWriteError):
        store.append(_make_event(event_id="dup"))
    # Connection is usable again after rollback.
    store.append(_make_event(event_id="fresh"))
    assert store.get("fresh") is not None


# --- query: multi-dimensional retrieval (R33.6) -----------------------------
def _seed_query_events(store: EventStore) -> None:
    """A small, deterministic fixture covering every query dimension."""
    store.append(_make_event(
        event_id="q1",
        event_type=EventType.DECISION_REQUESTED,
        project_id="pA", task_id="tA", correlation_id="cA",
        created_at=datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    ))
    store.append(_make_event(
        event_id="q2",
        event_type=EventType.DECISION_APPROVED,
        project_id="pA", task_id="tB", correlation_id="cA",
        created_at=datetime(2024, 1, 2, 0, 0, 0, tzinfo=timezone.utc),
    ))
    store.append(_make_event(
        event_id="q3",
        event_type=EventType.DECISION_REQUESTED,
        project_id="pB", task_id="tA", correlation_id="cB",
        created_at=datetime(2024, 1, 3, 0, 0, 0, tzinfo=timezone.utc),
    ))


def test_query_no_filters_returns_full_stream_ordered(store: EventStore) -> None:
    _seed_query_events(store)
    assert [e.event_id for e in store.query()] == ["q1", "q2", "q3"]


def test_query_filters_by_event_type(store: EventStore) -> None:
    _seed_query_events(store)
    result = store.query(event_type=EventType.DECISION_REQUESTED)
    assert [e.event_id for e in result] == ["q1", "q3"]


def test_query_filters_by_project_id(store: EventStore) -> None:
    _seed_query_events(store)
    assert [e.event_id for e in store.query(project_id="pA")] == ["q1", "q2"]


def test_query_filters_by_task_id(store: EventStore) -> None:
    _seed_query_events(store)
    assert [e.event_id for e in store.query(task_id="tA")] == ["q1", "q3"]


def test_query_filters_by_correlation_id(store: EventStore) -> None:
    _seed_query_events(store)
    assert [e.event_id for e in store.query(correlation_id="cA")] == ["q1", "q2"]


def test_query_filters_by_time_window_inclusive(store: EventStore) -> None:
    _seed_query_events(store)
    result = store.query(
        start_time=datetime(2024, 1, 2, 0, 0, 0, tzinfo=timezone.utc),
        end_time=datetime(2024, 1, 3, 0, 0, 0, tzinfo=timezone.utc),
    )
    assert [e.event_id for e in result] == ["q2", "q3"]


def test_query_combines_filters_with_and_semantics(store: EventStore) -> None:
    _seed_query_events(store)
    result = store.query(
        event_type=EventType.DECISION_REQUESTED, task_id="tA", project_id="pA"
    )
    assert [e.event_id for e in result] == ["q1"]


def test_query_no_match_returns_empty(store: EventStore) -> None:
    _seed_query_events(store)
    assert store.query(project_id="does-not-exist") == []


def test_query_is_deterministic_regardless_of_insert_order(
    store: EventStore,
) -> None:
    # Insert out of chronological order; ordering must be by (created_at, id).
    store.append(_make_event(
        event_id="late", created_at=datetime(2024, 6, 1, tzinfo=timezone.utc)
    ))
    store.append(_make_event(
        event_id="early", created_at=datetime(2024, 1, 1, tzinfo=timezone.utc)
    ))
    assert [e.event_id for e in store.query()] == ["early", "late"]


def test_query_round_trips_full_event(store: EventStore) -> None:
    original = _make_event(event_id="rt")
    store.append(original)
    [fetched] = store.query(event_type=original.event_type)
    assert fetched == original


def test_query_does_not_mutate_stream(
    store: EventStore, db: sqlite3.Connection
) -> None:
    _seed_query_events(store)
    store.query(project_id="pA")
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 3
