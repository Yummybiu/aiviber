"""Unit tests for :class:`CheckpointStore` (spec task 3.1, Req 24).

Verifies the load-bearing atomic-checkpoint guarantees against a real on-disk
SQLite database:

* :meth:`commit_cycle` persists session state + Run_Log + events + artifact +
  the ``is_complete=1`` marker all-or-nothing (R24.1);
* :meth:`recover` reads only the latest complete checkpoint and rehydrates the
  session, Run_Log and the four Ledger projections (R24.3 / R24.4);
* with no checkpoint, recovery reports ``recovered=False`` and writes nothing
  (R24.5);
* a write failure rolls back and preserves the prior successful checkpoint with
  no partial data surviving (R24.2 / R24.3).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import (
    Artifact,
    Event,
    EventType,
    WorkSession,
)
from dual_ai_orchestrator.persistence import init_db
from dual_ai_orchestrator.persistence.checkpoint_store import (
    CheckpointStore,
    CheckpointWriteError,
    RunLogEntry,
)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def store(db: sqlite3.Connection) -> CheckpointStore:
    return CheckpointStore(db)


def _session(cycles: int = 0) -> WorkSession:
    return WorkSession(
        session_id="s1",
        project_id="p1",
        status="RUNNING",
        completed_cycles=cycles,
        iteration_limit=20,
    )


def _event(event_id: str) -> Event:
    return Event(
        event_id=event_id,
        project_id="p1",
        task_id="t1",
        event_type=EventType.EXPERIMENT_COMPLETED,
        payload_json={"ok": True},
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        actor_type="control_plane",
        actor_id="cp",
        constitution_version=1,
        correlation_id="c1",
        causation_id=None,
    )


def test_commit_cycle_and_recover_roundtrip(store: CheckpointStore) -> None:
    artifact = Artifact(
        artifact_id="art1",
        version=1,
        cycle_seq=1,
        content="draft",
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    ref = store.commit_cycle(
        session=_session(cycles=1),
        cycle_seq=1,
        events=[_event("e1")],
        run_log=[RunLogEntry(entry_type="cycle", content="cycle 1 done")],
        artifact=artifact,
    )
    assert ref.cycle_seq == 1

    recovered = store.recover("s1")
    assert recovered.recovered is True
    assert recovered.session is not None
    assert recovered.session.completed_cycles == 1
    assert recovered.checkpoint is not None
    assert recovered.checkpoint.cycle_seq == 1
    assert len(recovered.run_log) == 1
    # The EXPERIMENT_COMPLETED event projects into the experiment ledger.
    assert len(recovered.experiment_ledger) == 1


def test_recover_latest_complete_checkpoint(store: CheckpointStore) -> None:
    store.commit_cycle(session=_session(cycles=1), cycle_seq=1)
    store.commit_cycle(session=_session(cycles=2), cycle_seq=2)
    recovered = store.recover("s1")
    assert recovered.checkpoint.cycle_seq == 2
    assert recovered.session.completed_cycles == 2


def test_recover_without_checkpoint_is_unrecovered(store: CheckpointStore) -> None:
    result = store.recover("nope")
    assert result.recovered is False
    assert result.checkpoint is None
    assert result.session is None


def test_failed_write_preserves_prior_checkpoint(
    store: CheckpointStore, db: sqlite3.Connection
) -> None:
    store.commit_cycle(session=_session(cycles=1), cycle_seq=1)

    # Force a failure inside the second commit by passing an event whose id
    # collides with one already written in the same transaction (PK violation),
    # so the whole cycle rolls back.
    dup = _event("dup")
    with pytest.raises(CheckpointWriteError):
        store.commit_cycle(
            session=_session(cycles=2),
            cycle_seq=2,
            events=[dup, dup],  # duplicate PK within the txn -> IntegrityError
        )

    # The prior complete checkpoint is intact; no partial cycle-2 data survives.
    recovered = store.recover("s1")
    assert recovered.checkpoint.cycle_seq == 1
    assert recovered.session.completed_cycles == 1
    n = db.execute("SELECT COUNT(*) AS n FROM checkpoints WHERE cycle_seq = 2").fetchone()["n"]
    assert n == 0
