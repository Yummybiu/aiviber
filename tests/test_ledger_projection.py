"""Unit tests for the four Ledger projections + provenance traces (task 2.4).

Covers, against a real on-disk SQLite database:

* :meth:`LedgerProjection.project` returns exactly the events whose
  ``event_type`` belongs to each ledger's type set, matching a reference
  filter, ordered deterministically (R33.4 / R19.1);
* every projected entry is traceable back to its source Event (R19.8);
* optional filters (project_id / task_id / correlation_id / time window) narrow
  the projection correctly;
* the three provenance traces hold (R33.5 / R19.9):
  - ``trace_claim_to_artifact`` walks ``claim -> result_hash -> Artifact``;
  - ``trace_cost_to_task`` maps a cost event to its ``task_id``;
  - ``trace_state_change_to_actor`` maps any event to ``actor_id`` +
    ``causation_id``.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from dual_ai_orchestrator.common.models import Event, EventType
from dual_ai_orchestrator.persistence import (
    LEDGER_EVENT_TYPES,
    EventStore,
    LedgerProjection,
    LedgerType,
    StateProvenance,
    init_db,
)

_BASE_TS = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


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


@pytest.fixture
def projection(db: sqlite3.Connection) -> LedgerProjection:
    return LedgerProjection(db)


_SEQ = {"n": 0}


def _make_event(event_type: EventType, **overrides) -> Event:
    _SEQ["n"] += 1
    n = _SEQ["n"]
    base = dict(
        event_id=f"e{n}",
        project_id="p1",
        task_id="t1",
        event_type=event_type,
        payload_json={},
        created_at=_BASE_TS + timedelta(seconds=n),
        actor_type="control_plane",
        actor_id="control_plane",
        constitution_version=1,
        correlation_id="corr-1",
        causation_id=None,
    )
    base.update(overrides)
    return Event(**base)


# --- projection correctness (R33.4 / R19.1) ---------------------------------
def test_project_returns_only_matching_event_types(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.DECISION_REQUESTED))
    store.append(_make_event(EventType.DECISION_APPROVED))
    store.append(_make_event(EventType.EXPERIMENT_STARTED))
    store.append(_make_event(EventType.MODEL_CALL_RESERVED))
    store.append(_make_event(EventType.INCIDENT_CREATED))

    decision = projection.project(LedgerType.DECISION)
    assert {e.event_type for e in decision} == {
        EventType.DECISION_REQUESTED,
        EventType.DECISION_APPROVED,
    }


@pytest.mark.parametrize("ledger_type", list(LedgerType))
def test_project_matches_reference_filter(
    store: EventStore, projection: LedgerProjection, ledger_type: LedgerType
) -> None:
    # Append one event of every ledger event_type plus a couple of duplicates.
    all_types = [et for types in LEDGER_EVENT_TYPES.values() for et in types]
    appended = [store.append(_make_event(et)) for et in all_types]

    expected_ids = sorted(
        e.event_id
        for e in appended
        if e.event_type in LEDGER_EVENT_TYPES[ledger_type]
    )
    projected_ids = sorted(e.event_id for e in projection.project(ledger_type))
    assert projected_ids == expected_ids


def test_correction_appended_lands_in_decision_ledger(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.DECISION_REQUESTED, event_id="orig"))
    store.append_correction("orig", {"reason": "fix"})

    types = {e.event_type for e in projection.project(LedgerType.DECISION)}
    assert EventType.CORRECTION_APPENDED in types


def test_project_empty_returns_empty_list(projection: LedgerProjection) -> None:
    assert projection.project(LedgerType.INCIDENT) == []


def test_project_ordered_by_created_at(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.INCIDENT_RESOLVED, event_id="late",
                             created_at=_BASE_TS + timedelta(seconds=100)))
    store.append(_make_event(EventType.INCIDENT_CREATED, event_id="early",
                             created_at=_BASE_TS + timedelta(seconds=1)))
    entries = projection.project(LedgerType.INCIDENT)
    assert [e.event_id for e in entries] == ["early", "late"]


# --- traceability of each entry to its source Event (R19.8) -----------------
def test_each_entry_traces_to_source_event(
    store: EventStore, projection: LedgerProjection
) -> None:
    appended = store.append(_make_event(EventType.MODEL_CALL_SETTLED))
    [entry] = projection.project(LedgerType.COST)
    assert entry.event_id == appended.event_id
    source = projection.source_event(entry)
    assert source is not None
    assert source.event_id == appended.event_id
    assert source.event_type == EventType.MODEL_CALL_SETTLED


# --- filters ----------------------------------------------------------------
def test_project_filters_by_task_id(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.DECISION_REQUESTED, task_id="ta"))
    store.append(_make_event(EventType.DECISION_REQUESTED, task_id="tb"))
    entries = projection.project(LedgerType.DECISION, task_id="ta")
    assert len(entries) == 1
    assert entries[0].task_id == "ta"


def test_project_filters_by_project_and_correlation(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.DECISION_REQUESTED, project_id="pX",
                             correlation_id="cX"))
    store.append(_make_event(EventType.DECISION_REQUESTED, project_id="pY",
                             correlation_id="cY"))
    entries = projection.project(LedgerType.DECISION, project_id="pX",
                                 correlation_id="cX")
    assert len(entries) == 1
    assert entries[0].project_id == "pX"


def test_project_filters_by_time_window(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.EXPERIMENT_STARTED, event_id="t10",
                             created_at=_BASE_TS + timedelta(seconds=10)))
    store.append(_make_event(EventType.EXPERIMENT_STARTED, event_id="t20",
                             created_at=_BASE_TS + timedelta(seconds=20)))
    store.append(_make_event(EventType.EXPERIMENT_STARTED, event_id="t30",
                             created_at=_BASE_TS + timedelta(seconds=30)))
    entries = projection.project(
        LedgerType.EXPERIMENT,
        start_time=_BASE_TS + timedelta(seconds=15),
        end_time=_BASE_TS + timedelta(seconds=25),
    )
    assert [e.event_id for e in entries] == ["t20"]


# --- trace_claim_to_artifact: claim -> result_hash -> Artifact (R33.5) ------
def test_trace_claim_to_artifact_walks_chain(
    store: EventStore, projection: LedgerProjection
) -> None:
    # Claim C1 is supported by two result hashes.
    store.append(_make_event(
        EventType.DECISION_APPROVED,
        payload_json={"claim_id": "C1", "result_hashes": ["h1", "h2"]},
    ))
    # Each result hash is produced by an experiment linked to an artifact.
    store.append(_make_event(
        EventType.EXPERIMENT_COMPLETED,
        payload_json={"result_hash": "h1", "artifact_id": "A1"},
    ))
    store.append(_make_event(
        EventType.EXPERIMENT_COMPLETED,
        payload_json={"result_hash": "h2", "artifact_id": "A2"},
    ))
    # An unrelated artifact for a different hash must not appear.
    store.append(_make_event(
        EventType.EXPERIMENT_COMPLETED,
        payload_json={"result_hash": "other", "artifact_id": "A9"},
    ))

    assert projection.trace_claim_to_artifact("C1") == ["A1", "A2"]


def test_trace_claim_to_artifact_supports_claim_ids_list(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(
        EventType.EXPERIMENT_COMPLETED,
        payload_json={"claim_ids": ["C1", "C2"], "result_hash": "h1"},
    ))
    store.append(_make_event(
        EventType.EXPERIMENT_COMPLETED,
        payload_json={"result_hashes": ["h1"], "artifact_ids": ["A1"]},
    ))
    assert projection.trace_claim_to_artifact("C2") == ["A1"]


def test_trace_claim_to_artifact_empty_when_no_evidence(
    store: EventStore, projection: LedgerProjection
) -> None:
    # A claim recorded without any result hash has no backing artifact.
    store.append(_make_event(
        EventType.DECISION_APPROVED, payload_json={"claim_id": "C1"}
    ))
    assert projection.trace_claim_to_artifact("C1") == []
    assert projection.trace_claim_to_artifact("unknown") == []


# --- trace_cost_to_task (R33.5) ---------------------------------------------
def test_trace_cost_to_task_returns_task_id(
    store: EventStore, projection: LedgerProjection
) -> None:
    ev = store.append(_make_event(EventType.MODEL_CALL_SETTLED, task_id="t42"))
    assert projection.trace_cost_to_task(ev.event_id) == "t42"


def test_trace_cost_to_task_rejects_non_cost_event(
    store: EventStore, projection: LedgerProjection
) -> None:
    ev = store.append(_make_event(EventType.DECISION_REQUESTED))
    with pytest.raises(ValueError):
        projection.trace_cost_to_task(ev.event_id)


def test_trace_cost_to_task_missing_event_raises(
    projection: LedgerProjection,
) -> None:
    with pytest.raises(LookupError):
        projection.trace_cost_to_task("nope")


# --- trace_state_change_to_actor (R33.5 / R19.9) ----------------------------
def test_trace_state_change_to_actor(
    store: EventStore, projection: LedgerProjection
) -> None:
    root = store.append(_make_event(
        EventType.DECISION_REQUESTED, event_id="root",
        actor_type="executor", actor_id="model-a", causation_id=None,
    ))
    child = store.append(_make_event(
        EventType.DECISION_APPROVED, event_id="child",
        actor_type="supervisor", actor_id="model-b", causation_id="root",
    ))

    assert projection.trace_state_change_to_actor(root.event_id) == StateProvenance(
        actor_id="model-a", causation_id=None
    )
    assert projection.trace_state_change_to_actor(child.event_id) == StateProvenance(
        actor_id="model-b", causation_id="root"
    )


def test_trace_state_change_missing_event_raises(
    projection: LedgerProjection,
) -> None:
    with pytest.raises(LookupError):
        projection.trace_state_change_to_actor("nope")


# --- ledger retrieval entry point: query (R19.7) ----------------------------
def test_query_by_ledger_type_only(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.DECISION_REQUESTED))
    store.append(_make_event(EventType.EXPERIMENT_STARTED))
    store.append(_make_event(EventType.MODEL_CALL_RESERVED))

    decision = projection.query(ledger_type=LedgerType.DECISION)
    assert {e.event_type for e in decision} == {EventType.DECISION_REQUESTED}


def test_query_matches_project_for_same_filters(
    store: EventStore, projection: LedgerProjection
) -> None:
    # query is a thin facade over project; for the R19.7 filter shape the two
    # must return identical results.
    store.append(_make_event(EventType.EXPERIMENT_STARTED, task_id="ta",
                             created_at=_BASE_TS + timedelta(seconds=10)))
    store.append(_make_event(EventType.EXPERIMENT_COMPLETED, task_id="ta",
                             created_at=_BASE_TS + timedelta(seconds=20)))
    store.append(_make_event(EventType.EXPERIMENT_STARTED, task_id="tb",
                             created_at=_BASE_TS + timedelta(seconds=30)))

    window = dict(
        task_id="ta",
        start_time=_BASE_TS + timedelta(seconds=5),
        end_time=_BASE_TS + timedelta(seconds=25),
    )
    via_query = projection.query(ledger_type=LedgerType.EXPERIMENT, **window)
    via_project = projection.project(LedgerType.EXPERIMENT, **window)
    assert via_query == via_project
    assert [e.task_id for e in via_query] == ["ta", "ta"]


def test_query_filters_by_related_task(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.INCIDENT_CREATED, task_id="ta"))
    store.append(_make_event(EventType.INCIDENT_CREATED, task_id="tb"))
    entries = projection.query(ledger_type=LedgerType.INCIDENT, task_id="ta")
    assert len(entries) == 1
    assert entries[0].task_id == "ta"


def test_query_filters_by_time_window(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.MODEL_CALL_SETTLED, event_id="c10",
                             created_at=_BASE_TS + timedelta(seconds=10)))
    store.append(_make_event(EventType.MODEL_CALL_SETTLED, event_id="c20",
                             created_at=_BASE_TS + timedelta(seconds=20)))
    store.append(_make_event(EventType.MODEL_CALL_SETTLED, event_id="c30",
                             created_at=_BASE_TS + timedelta(seconds=30)))
    entries = projection.query(
        ledger_type=LedgerType.COST,
        start_time=_BASE_TS + timedelta(seconds=15),
        end_time=_BASE_TS + timedelta(seconds=25),
    )
    assert [e.event_id for e in entries] == ["c20"]


def test_query_ordered_deterministically(
    store: EventStore, projection: LedgerProjection
) -> None:
    store.append(_make_event(EventType.INCIDENT_RESOLVED, event_id="late",
                             created_at=_BASE_TS + timedelta(seconds=100)))
    store.append(_make_event(EventType.INCIDENT_CREATED, event_id="early",
                             created_at=_BASE_TS + timedelta(seconds=1)))
    entries = projection.query(ledger_type=LedgerType.INCIDENT)
    assert [e.event_id for e in entries] == ["early", "late"]


def test_query_empty_returns_empty_list(projection: LedgerProjection) -> None:
    assert projection.query(ledger_type=LedgerType.COST) == []
