# Feature: dual-ai-research-orchestrator, Property 15
"""Property 15: checkpoint atomicity - only complete checkpoints are observable.

Validates: Requirements 24.1, 24.2, 24.3

Strategy: drive :class:`CheckpointStore` through a random sequence of cycles
where, at randomly-chosen cycles, a persistence failure is injected *mid-write*
(a duplicate-event primary-key collision raised before the ``is_complete=1``
marker is written). After the whole sequence, recovery must observe only the
latest *complete* checkpoint and no partial cycle: a crash mid-write can never
leave a complete-but-partial checkpoint behind.

The injected failure mirrors a real torn write: the completeness marker lands
last inside the same transaction, so a failure before ``COMMIT`` rolls back the
session row, run-log rows and events together and preserves the prior
checkpoint (R24.2 / R24.3).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from hypothesis import given
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import Event, EventType, WorkSession
from dual_ai_orchestrator.common.testing import COMMON_SETTINGS
from dual_ai_orchestrator.persistence import init_db
from dual_ai_orchestrator.persistence.checkpoint_store import (
    CheckpointStore,
    CheckpointWriteError,
    RunLogEntry,
)


def _session(cycles: int) -> WorkSession:
    return WorkSession(
        session_id="s1",
        project_id="p1",
        status="RUNNING",
        completed_cycles=cycles,
        iteration_limit=100,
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


@COMMON_SETTINGS
@given(fail_flags=st.lists(st.booleans(), min_size=1, max_size=10))
def test_only_complete_checkpoints_are_observable(fail_flags: list[bool]) -> None:
    conn: sqlite3.Connection = init_db(":memory:")
    try:
        store = CheckpointStore(conn)

        last_successful_cycle: int | None = None
        n_successful = 0
        for idx, should_fail in enumerate(fail_flags):
            cycle_seq = idx + 1
            if should_fail:
                # Inject a mid-write failure: two events sharing a primary key
                # collide inside the transaction, *before* the is_complete marker.
                dup = _event(f"dup-{cycle_seq}")
                try:
                    store.commit_cycle(
                        session=_session(cycle_seq),
                        cycle_seq=cycle_seq,
                        events=[dup, dup],
                        run_log=[RunLogEntry(entry_type="cycle", content="partial")],
                    )
                    raise AssertionError("expected CheckpointWriteError")
                except CheckpointWriteError:
                    pass
            else:
                store.commit_cycle(
                    session=_session(cycle_seq),
                    cycle_seq=cycle_seq,
                    events=[_event(f"ok-{cycle_seq}")],
                    run_log=[RunLogEntry(entry_type="cycle", content="done")],
                )
                last_successful_cycle = cycle_seq
                n_successful += 1

            # No failed cycle ever leaves a checkpoint row behind.
            failed_rows = conn.execute(
                "SELECT COUNT(*) AS n FROM checkpoints WHERE cycle_seq = ? "
                "AND is_complete = 0",
                (cycle_seq,),
            ).fetchone()["n"]
            assert failed_rows == 0

        # Exactly the successful cycles produced complete checkpoints.
        complete = conn.execute(
            "SELECT COUNT(*) AS n FROM checkpoints WHERE is_complete = 1"
        ).fetchone()["n"]
        assert complete == n_successful

        recovered = store.recover("s1")
        if last_successful_cycle is None:
            # Every cycle failed: nothing complete to recover from (R24.5).
            assert recovered.recovered is False
            assert recovered.checkpoint is None
        else:
            # Recovery observes only the latest COMPLETE checkpoint (R24.3).
            assert recovered.recovered is True
            assert recovered.checkpoint is not None
            assert recovered.checkpoint.cycle_seq == last_successful_cycle
            assert recovered.session.completed_cycles == last_successful_cycle
    finally:
        conn.close()
