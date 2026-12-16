"""Unit tests for :class:`OutboxDispatcher` (spec task 3.6, Req 26).

Covers, against a real on-disk SQLite database, the Non_Idempotent_External_Effect
three-phase outbox and Ambiguous_Outcome handling:

* Intent -> Dispatch -> Reconcile happy path (R26.4 / R26.5) with the
  ``OUTBOX_DISPATCHED`` / ``OUTBOX_RECONCILED`` events emitted;
* ambiguous reconcile pauses the task to ``PAUSED_AMBIGUOUS_OUTCOME``, forbids
  auto-replay (R26.7) and force-escalates declaring ``provider_side_uncertainty``
  (R26.6 / R26.9);
* a task leaves ``PAUSED_AMBIGUOUS_OUTCOME`` only via :meth:`resolve_ambiguous`
  (Human / deterministic adjudication, R26.8);
* idempotency of dispatch/reconcile and illegal-phase rejection.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.common.models import (
    EventType,
    SideEffectClass,
    TaskState,
)
from dual_ai_orchestrator.persistence import EventStore, init_db
from dual_ai_orchestrator.control_plane.outbox_dispatcher import (
    IllegalOutboxPhaseError,
    OutboxDispatcher,
    OutboxPhase,
    OutboxRecordNotFoundError,
    ReconcileVerdict,
    RecordingOutboxEscalationHook,
)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def hook() -> RecordingOutboxEscalationHook:
    return RecordingOutboxEscalationHook()


@pytest.fixture
def dispatcher(
    db: sqlite3.Connection, hook: RecordingOutboxEscalationHook
) -> OutboxDispatcher:
    return OutboxDispatcher(
        db,
        EventStore(db),
        project_id="p1",
        constitution_version=1,
        escalation_hook=hook,
    )


def _count_events(db: sqlite3.Connection, event_type: EventType) -> int:
    return int(
        db.execute(
            "SELECT COUNT(*) AS n FROM events WHERE event_type = ?",
            (event_type.value,),
        ).fetchone()["n"]
    )


def _intent(dispatcher: OutboxDispatcher, key: str = "submit:paper:v1") -> str:
    dispatcher.record_intent(idempotency_key=key, task_id="t1")
    return key


# --- Intent -> Dispatch -> Reconcile happy path (R26.4 / R26.5) -------------
def test_intent_persists_outbox_row(dispatcher: OutboxDispatcher) -> None:
    outcome = dispatcher.record_intent(
        idempotency_key="k1",
        task_id="t1",
        side_effect_class=SideEffectClass.NON_IDEMPOTENT_EXTERNAL,
    )
    assert outcome.created is True
    assert outcome.phase is OutboxPhase.INTENT
    record = dispatcher.get("k1")
    assert record is not None
    assert record.phase is OutboxPhase.INTENT
    assert record.task_id == "t1"


def test_intent_is_idempotent(dispatcher: OutboxDispatcher) -> None:
    dispatcher.record_intent(idempotency_key="k1", task_id="t1")
    again = dispatcher.record_intent(idempotency_key="k1", task_id="t1")
    assert again.created is False
    assert again.phase is OutboxPhase.INTENT


def test_dispatch_marks_dispatched_and_emits_event(
    dispatcher: OutboxDispatcher, db: sqlite3.Connection
) -> None:
    key = _intent(dispatcher)
    outcome = dispatcher.dispatch(key)
    assert outcome.dispatched is True
    assert outcome.phase is OutboxPhase.DISPATCHED
    assert dispatcher.get(key).phase is OutboxPhase.DISPATCHED
    assert _count_events(db, EventType.OUTBOX_DISPATCHED) == 1


def test_dispatch_is_idempotent(
    dispatcher: OutboxDispatcher, db: sqlite3.Connection
) -> None:
    key = _intent(dispatcher)
    dispatcher.dispatch(key)
    second = dispatcher.dispatch(key)
    assert second.dispatched is False
    # No second OUTBOX_DISPATCHED event.
    assert _count_events(db, EventType.OUTBOX_DISPATCHED) == 1


def test_reconcile_executed_marks_reconciled_and_emits_event(
    dispatcher: OutboxDispatcher, db: sqlite3.Connection
) -> None:
    key = _intent(dispatcher)
    dispatcher.dispatch(key)
    outcome = dispatcher.reconcile(
        key, ReconcileVerdict.EXECUTED, result_hash="rh-1"
    )
    assert outcome.reconciled is True
    assert outcome.phase is OutboxPhase.RECONCILED
    record = dispatcher.get(key)
    assert record.phase is OutboxPhase.RECONCILED
    assert record.result_hash == "rh-1"
    assert _count_events(db, EventType.OUTBOX_RECONCILED) == 1


def test_reconcile_executed_is_idempotent(
    dispatcher: OutboxDispatcher, db: sqlite3.Connection
) -> None:
    key = _intent(dispatcher)
    dispatcher.dispatch(key)
    dispatcher.reconcile(key, ReconcileVerdict.EXECUTED, result_hash="rh-1")
    again = dispatcher.reconcile(key, ReconcileVerdict.EXECUTED)
    assert again.reconciled is True
    # No duplicate OUTBOX_RECONCILED event on the idempotent re-call.
    assert _count_events(db, EventType.OUTBOX_RECONCILED) == 1


# --- NOT_EXECUTED -> safe to re-dispatch ------------------------------------
def test_reconcile_not_executed_reverts_to_intent(
    dispatcher: OutboxDispatcher,
) -> None:
    key = _intent(dispatcher)
    dispatcher.dispatch(key)
    outcome = dispatcher.reconcile(key, ReconcileVerdict.NOT_EXECUTED)
    assert outcome.safe_to_redispatch is True
    assert outcome.phase is OutboxPhase.INTENT
    assert dispatcher.get(key).phase is OutboxPhase.INTENT


# --- Ambiguous outcome (R26.6 / R26.7 / R26.9) ------------------------------
def test_reconcile_ambiguous_pauses_forbids_replay_and_escalates(
    dispatcher: OutboxDispatcher,
    hook: RecordingOutboxEscalationHook,
    db: sqlite3.Connection,
) -> None:
    key = _intent(dispatcher)
    dispatcher.dispatch(key)
    outcome = dispatcher.reconcile(
        key, ReconcileVerdict.AMBIGUOUS, current_task_state=TaskState.RUNNING
    )

    # Phase set to AMBIGUOUS; task moved to PAUSED_AMBIGUOUS_OUTCOME.
    assert outcome.ambiguous is True
    assert outcome.phase is OutboxPhase.AMBIGUOUS
    assert outcome.new_task_state is TaskState.PAUSED_AMBIGUOUS_OUTCOME
    # Core invariant (R26.7 / R15.6): never auto-replay.
    assert outcome.auto_replay_forbidden is True
    assert outcome.safe_to_redispatch is False
    # Forced escalation through the interface boundary, declaring uncertainty.
    assert outcome.requires_escalation is True
    assert outcome.escalation_ref is not None
    assert outcome.provider_side_uncertainty is True
    assert len(hook.calls) == 1
    assert hook.calls[0].provider_side_uncertainty is True
    assert hook.calls[0].idempotency_key == key
    # No OUTBOX_RECONCILED was emitted for an ambiguous outcome.
    assert _count_events(db, EventType.OUTBOX_RECONCILED) == 0


def test_ambiguous_resolved_executed_reconciles_and_resumes(
    dispatcher: OutboxDispatcher, db: sqlite3.Connection
) -> None:
    key = _intent(dispatcher)
    dispatcher.dispatch(key)
    dispatcher.reconcile(key, ReconcileVerdict.AMBIGUOUS)

    resolved = dispatcher.resolve_ambiguous(
        key, executed=True, result_hash="rh-late"
    )
    assert resolved.reconciled is True
    assert resolved.phase is OutboxPhase.RECONCILED
    # Task released PAUSED_AMBIGUOUS_OUTCOME -> RUNNING (AMBIGUOUS_RESOLVED).
    assert resolved.new_task_state is TaskState.RUNNING
    assert dispatcher.get(key).result_hash == "rh-late"
    assert _count_events(db, EventType.OUTBOX_RECONCILED) == 1


def test_ambiguous_resolved_not_executed_reverts_to_intent(
    dispatcher: OutboxDispatcher,
) -> None:
    key = _intent(dispatcher)
    dispatcher.dispatch(key)
    dispatcher.reconcile(key, ReconcileVerdict.AMBIGUOUS)

    resolved = dispatcher.resolve_ambiguous(key, executed=False)
    assert resolved.safe_to_redispatch is True
    assert resolved.phase is OutboxPhase.INTENT
    assert resolved.new_task_state is TaskState.RUNNING


def test_resolve_ambiguous_rejected_when_not_ambiguous(
    dispatcher: OutboxDispatcher,
) -> None:
    key = _intent(dispatcher)
    dispatcher.dispatch(key)
    with pytest.raises(IllegalOutboxPhaseError):
        dispatcher.resolve_ambiguous(key, executed=True)


# --- illegal phase / missing record -----------------------------------------
def test_dispatch_unknown_record_raises(dispatcher: OutboxDispatcher) -> None:
    with pytest.raises(OutboxRecordNotFoundError):
        dispatcher.dispatch("missing")


def test_reconcile_from_intent_is_allowed(dispatcher: OutboxDispatcher) -> None:
    # A never-dispatched intent that probes as not executed stays re-dispatchable.
    key = _intent(dispatcher)
    outcome = dispatcher.reconcile(key, ReconcileVerdict.NOT_EXECUTED)
    assert outcome.phase is OutboxPhase.INTENT
    assert outcome.safe_to_redispatch is True


def test_scan_unreconciled_lists_intent_and_dispatched(
    dispatcher: OutboxDispatcher,
) -> None:
    dispatcher.record_intent(idempotency_key="k_intent", task_id="t1")
    dispatcher.record_intent(idempotency_key="k_dispatched", task_id="t2")
    dispatcher.dispatch("k_dispatched")
    dispatcher.record_intent(idempotency_key="k_done", task_id="t3")
    dispatcher.dispatch("k_done")
    dispatcher.reconcile("k_done", ReconcileVerdict.EXECUTED)

    keys = {r.idempotency_key for r in dispatcher.scan_unreconciled()}
    assert keys == {"k_intent", "k_dispatched"}
