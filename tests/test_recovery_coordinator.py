"""Unit tests for :class:`RecoveryCoordinator` (spec task 3.8, Req 24.6 / 15.4).

Verifies, against a real on-disk SQLite database, that recovery:

* resumes from the cycle *after* the latest persisted Cycle (R24.6) and reports
  ``recovered=False`` when no complete checkpoint exists (R24.5);
* scans ``INTENT`` / ``DISPATCHED`` outbox records and resolves each by the
  injected probe's verdict - reconciling proven effects, making
  proven-not-executed re-dispatchable, and **never blindly redoing** them
  (R15.4 / R26.7);
* moves a task to ``PAUSED_AMBIGUOUS_OUTCOME`` and force-escalates when the probe
  cannot prove the effect's status (R26.6 / R11.8).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import TaskState, WorkSession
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


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def checkpoints(db: sqlite3.Connection) -> CheckpointStore:
    return CheckpointStore(db)


@pytest.fixture
def hook() -> RecordingOutboxEscalationHook:
    return RecordingOutboxEscalationHook()


@pytest.fixture
def dispatcher(
    db: sqlite3.Connection, hook: RecordingOutboxEscalationHook
) -> OutboxDispatcher:
    return OutboxDispatcher(
        db, EventStore(db), project_id="p1", escalation_hook=hook
    )


@pytest.fixture
def coordinator(
    checkpoints: CheckpointStore, dispatcher: OutboxDispatcher
) -> RecoveryCoordinator:
    return RecoveryCoordinator(checkpoints, dispatcher)


def _session(cycles: int) -> WorkSession:
    return WorkSession(
        session_id="s1",
        project_id="p1",
        status="RUNNING",
        completed_cycles=cycles,
        iteration_limit=20,
    )


def _persist_cycles(checkpoints: CheckpointStore, up_to: int) -> None:
    for seq in range(1, up_to + 1):
        checkpoints.commit_cycle(session=_session(seq), cycle_seq=seq)


# --- resume from next cycle (R24.6) -----------------------------------------
def test_recover_resumes_from_next_cycle(
    coordinator: RecoveryCoordinator, checkpoints: CheckpointStore
) -> None:
    _persist_cycles(checkpoints, up_to=3)
    plan = coordinator.recover("s1", probe=lambda k, p: ReconcileVerdict.EXECUTED)
    assert plan.recovered is True
    assert plan.last_persisted_cycle == 3
    # Continue from the cycle AFTER the last persisted one (no repeat, R24.6).
    assert plan.resume_from_cycle == 4


def test_recover_without_checkpoint_is_unrecovered(
    coordinator: RecoveryCoordinator,
) -> None:
    plan = coordinator.recover("nope", probe=lambda k, p: ReconcileVerdict.EXECUTED)
    assert plan.recovered is False
    assert plan.resume_from_cycle is None
    assert plan.checkpoint is None


# --- outbox scan: reconcile proven effects, never blindly redo (R15.4) ------
def test_recover_reconciles_proven_executed_effect(
    coordinator: RecoveryCoordinator,
    checkpoints: CheckpointStore,
    dispatcher: OutboxDispatcher,
) -> None:
    _persist_cycles(checkpoints, up_to=1)
    # A dispatched-but-not-reconciled effect survives the crash.
    dispatcher.record_intent(idempotency_key="email:bob", task_id="t1")
    dispatcher.dispatch("email:bob")

    # Probe proves it actually took effect: reconcile, do NOT re-run.
    plan = coordinator.recover(
        "s1", probe=lambda k, p: ReconcileVerdict.EXECUTED
    )
    assert len(plan.resolutions) == 1
    res = plan.resolutions[0]
    assert res.scanned_phase is OutboxPhase.DISPATCHED
    assert res.outcome.reconciled is True
    assert dispatcher.get("email:bob").phase is OutboxPhase.RECONCILED
    assert plan.paused_tasks == ()


def test_recover_makes_not_executed_redispatchable(
    coordinator: RecoveryCoordinator,
    checkpoints: CheckpointStore,
    dispatcher: OutboxDispatcher,
) -> None:
    _persist_cycles(checkpoints, up_to=1)
    dispatcher.record_intent(idempotency_key="charge:acct", task_id="t1")
    dispatcher.dispatch("charge:acct")

    plan = coordinator.recover(
        "s1", probe=lambda k, p: ReconcileVerdict.NOT_EXECUTED
    )
    res = plan.resolutions[0]
    assert res.outcome.safe_to_redispatch is True
    assert dispatcher.get("charge:acct").phase is OutboxPhase.INTENT


# --- ambiguous on recovery: pause + escalate, never replay (R26.6/R26.7) ----
def test_recover_ambiguous_pauses_and_escalates(
    coordinator: RecoveryCoordinator,
    checkpoints: CheckpointStore,
    dispatcher: OutboxDispatcher,
    hook: RecordingOutboxEscalationHook,
) -> None:
    _persist_cycles(checkpoints, up_to=2)
    dispatcher.record_intent(idempotency_key="submit:paper", task_id="t9")
    dispatcher.dispatch("submit:paper")

    plan = coordinator.recover(
        "s1", probe=lambda k, p: ReconcileVerdict.AMBIGUOUS
    )
    res = plan.resolutions[0]
    assert res.outcome.ambiguous is True
    assert res.outcome.auto_replay_forbidden is True
    assert res.outcome.new_task_state is TaskState.PAUSED_AMBIGUOUS_OUTCOME
    assert "t9" in plan.paused_tasks
    assert len(plan.escalations) == 1
    assert len(hook.calls) == 1
    assert hook.calls[0].provider_side_uncertainty is True
    # The effect is left AMBIGUOUS - never blindly redone.
    assert dispatcher.get("submit:paper").phase is OutboxPhase.AMBIGUOUS


def test_recover_uses_task_state_resolver(
    coordinator: RecoveryCoordinator,
    checkpoints: CheckpointStore,
    dispatcher: OutboxDispatcher,
) -> None:
    _persist_cycles(checkpoints, up_to=1)
    dispatcher.record_intent(idempotency_key="k1", task_id="t1")
    dispatcher.dispatch("k1")

    # A resolver supplying RUNNING lets the ambiguous transition reach
    # PAUSED_AMBIGUOUS_OUTCOME deterministically.
    plan = coordinator.recover(
        "s1",
        probe=lambda k, p: ReconcileVerdict.AMBIGUOUS,
        task_state_resolver=lambda task_id: TaskState.RUNNING,
    )
    assert plan.resolutions[0].outcome.new_task_state is TaskState.PAUSED_AMBIGUOUS_OUTCOME


def test_recover_with_no_outbox_records_is_clean(
    coordinator: RecoveryCoordinator, checkpoints: CheckpointStore
) -> None:
    _persist_cycles(checkpoints, up_to=2)
    plan = coordinator.recover("s1", probe=lambda k, p: ReconcileVerdict.EXECUTED)
    assert plan.resolutions == ()
    assert plan.paused_tasks == ()
    assert plan.resume_from_cycle == 3
