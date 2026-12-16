# Feature: dual-ai-research-orchestrator, Property 3
"""Property 3: recovery from a checkpoint repeats neither completed Cycles nor
already-recorded side effects.

Validates: Requirements 24.6, 15.4, 16.3, 11.8

Strategy: persist a random number of complete cycles, seed the outbox with a mix
of already-RECONCILED effects (recorded side effects) and still-pending
INTENT/DISPATCHED effects, then run :class:`RecoveryCoordinator` with an injected
probe at a random crash point. Recovery must resume from ``last_cycle + 1`` (no
completed Cycle re-run, R24.6), leave already-reconciled effects untouched (no
duplicate side effect, R15.4), and resolve pending effects by probe verdict
without ever blindly replaying them (R26.7 / R11.8).
"""

from __future__ import annotations

import sqlite3

from hypothesis import given
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import EventType, TaskState, WorkSession
from dual_ai_orchestrator.common.testing import CRITICAL_SETTINGS
from dual_ai_orchestrator.persistence import EventStore, init_db
from dual_ai_orchestrator.persistence.checkpoint_store import CheckpointStore
from dual_ai_orchestrator.control_plane.outbox_dispatcher import (
    OutboxDispatcher,
    OutboxPhase,
    ReconcileVerdict,
    RecordingOutboxEscalationHook,
)
from dual_ai_orchestrator.control_plane.recovery_coordinator import (
    RecoveryCoordinator,
)


def _session(cycles: int) -> WorkSession:
    return WorkSession(
        session_id="s1",
        project_id="p1",
        status="RUNNING",
        completed_cycles=cycles,
        iteration_limit=100,
    )


def _dispatched_event_count(conn: sqlite3.Connection, key: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) AS n FROM events "
        "WHERE event_type = ? AND json_extract(payload_json, '$.idempotency_key') = ?",
        (EventType.OUTBOX_DISPATCHED.value, key),
    ).fetchone()["n"]


@CRITICAL_SETTINGS
@given(
    persisted_cycles=st.integers(min_value=1, max_value=8),
    reconciled_keys=st.lists(st.integers(min_value=0, max_value=20), max_size=5, unique=True),
    pending=st.lists(
        st.tuples(
            st.integers(min_value=21, max_value=60),
            st.sampled_from(
                [
                    ReconcileVerdict.EXECUTED,
                    ReconcileVerdict.NOT_EXECUTED,
                    ReconcileVerdict.AMBIGUOUS,
                ]
            ),
            st.booleans(),  # dispatched before crash?
        ),
        max_size=6,
        unique_by=lambda t: t[0],
    ),
)
def test_recovery_repeats_no_cycle_or_recorded_side_effect(
    persisted_cycles: int,
    reconciled_keys: list[int],
    pending: list[tuple[int, ReconcileVerdict, bool]],
) -> None:
    conn: sqlite3.Connection = init_db(":memory:")
    try:
        checkpoints = CheckpointStore(conn)
        hook = RecordingOutboxEscalationHook()
        dispatcher = OutboxDispatcher(
            conn, EventStore(conn), project_id="p1", escalation_hook=hook
        )
        coordinator = RecoveryCoordinator(checkpoints, dispatcher)

        # --- persist complete cycles --------------------------------------
        for seq in range(1, persisted_cycles + 1):
            checkpoints.commit_cycle(session=_session(seq), cycle_seq=seq)

        # --- already-recorded side effects (RECONCILED before crash) ------
        reconciled_key_names: list[str] = []
        for n in reconciled_keys:
            key = f"done:{n}"
            reconciled_key_names.append(key)
            dispatcher.record_intent(idempotency_key=key, task_id=f"t{n}")
            dispatcher.dispatch(key)
            dispatcher.reconcile(key, ReconcileVerdict.EXECUTED, result_hash=f"rh{n}")
        dispatched_before = {
            key: _dispatched_event_count(conn, key) for key in reconciled_key_names
        }

        # --- pending effects surviving the crash --------------------------
        verdict_by_key: dict[str, ReconcileVerdict] = {}
        pending_key_names: list[str] = []
        for n, verdict, dispatched in pending:
            key = f"pending:{n}"
            pending_key_names.append(key)
            verdict_by_key[key] = verdict
            dispatcher.record_intent(idempotency_key=key, task_id=f"t{n}")
            if dispatched:
                dispatcher.dispatch(key)

        def probe(key: str, phase: OutboxPhase) -> ReconcileVerdict:
            return verdict_by_key[key]

        plan = coordinator.recover("s1", probe=probe)

        # --- 1. resume from the cycle AFTER the last persisted one (R24.6) -
        assert plan.recovered is True
        assert plan.last_persisted_cycle == persisted_cycles
        assert plan.resume_from_cycle == persisted_cycles + 1

        # --- 2. already-reconciled effects are NOT touched (R15.4) --------
        resolved_keys = {r.idempotency_key for r in plan.resolutions}
        for key in reconciled_key_names:
            assert key not in resolved_keys  # not re-scanned, not re-run
            assert dispatcher.get(key).phase is OutboxPhase.RECONCILED
            # No additional dispatch event => the side effect was not replayed.
            assert _dispatched_event_count(conn, key) == dispatched_before[key]

        # --- 3. pending effects resolved by verdict, never blindly redone --
        for key in pending_key_names:
            assert key in resolved_keys
            record = dispatcher.get(key)
            verdict = verdict_by_key[key]
            if verdict is ReconcileVerdict.EXECUTED:
                assert record.phase is OutboxPhase.RECONCILED
            elif verdict is ReconcileVerdict.NOT_EXECUTED:
                assert record.phase is OutboxPhase.INTENT
            else:  # AMBIGUOUS -> paused + escalated, never replayed (R11.8)
                assert record.phase is OutboxPhase.AMBIGUOUS
                assert key in {
                    r.idempotency_key
                    for r in plan.resolutions
                    if r.outcome.ambiguous
                }

        # --- 4. one escalation per ambiguous pending effect ----------------
        ambiguous_keys = [
            k for k in pending_key_names if verdict_by_key[k] is ReconcileVerdict.AMBIGUOUS
        ]
        assert len(plan.escalations) == len(ambiguous_keys)
        assert len(hook.calls) == len(ambiguous_keys)
    finally:
        conn.close()
