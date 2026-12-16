"""Unit tests for :class:`SideEffectGuard` (spec task 3.3, Req 15 / Req 26).

Covers, against a real on-disk SQLite database:

* idempotency-field landing (R15.1): :meth:`assign_task` persists the task's
  idempotency / side-effect fields and :meth:`record_result` writes
  ``result_hash`` (R15.5);
* Internal_State Exactly_Once_State_Transition (R26.1 / R26.2): a matching
  precondition advances state exactly once; a duplicate or mismatched
  precondition is rejected, the original state is preserved, and a
  ``STATE_TRANSITION_REJECTED`` event is appended;
* Idempotent_External_Effect Effectively_Once (R15.2 / R15.3 / R26.3):
  :meth:`guard_idempotent` skips an already-completed key (even without a
  receipt) and the ``ux_side_effect_once`` index keeps completion at-most-once;
* the three-tier :meth:`route` boundary, leaving Non_Idempotent to task 3.6.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.common.models import (
    EventType,
    SideEffectClass,
    SideEffectLevel,
    TaskState,
)
from dual_ai_orchestrator.persistence import EventStore, init_db
from dual_ai_orchestrator.control_plane.side_effect_guard import (
    SideEffectGuard,
    SideEffectSemantics,
    TaskNotFoundError,
    compute_result_hash,
    derive_idempotency_key,
)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def guard(db: sqlite3.Connection) -> SideEffectGuard:
    return SideEffectGuard(
        db, EventStore(db), project_id="p1", constitution_version=1
    )


def _count_events(db: sqlite3.Connection, event_type: EventType) -> int:
    row = db.execute(
        "SELECT COUNT(*) AS n FROM events WHERE event_type = ?",
        (event_type.value,),
    ).fetchone()
    return int(row["n"])


# --- idempotency-field landing (R15.1 / R15.5) ------------------------------
def test_assign_task_persists_idempotency_fields(guard: SideEffectGuard) -> None:
    task = guard.assign_task(
        task_id="t1",
        idempotency_key="experiment:abc",
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        side_effect_level=SideEffectLevel.REVERSIBLE_WRITE,
        state=TaskState.PENDING,
    )
    assert task.task_id == "t1"
    assert task.attempt_id  # auto-generated
    assert task.result_hash is None

    loaded = guard.get_task("t1", task.attempt_id)
    assert loaded is not None
    assert loaded.idempotency_key == "experiment:abc"
    assert loaded.side_effect_class is SideEffectClass.INTERNAL_STATE
    assert loaded.side_effect_level is SideEffectLevel.REVERSIBLE_WRITE
    assert loaded.state is TaskState.PENDING


def test_assign_duplicate_attempt_is_rejected(guard: SideEffectGuard) -> None:
    guard.assign_task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="k1",
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        side_effect_level=SideEffectLevel.PURE,
    )
    with pytest.raises(ValueError):
        guard.assign_task(
            task_id="t1",
            attempt_id="a1",
            idempotency_key="k1",
            side_effect_class=SideEffectClass.INTERNAL_STATE,
            side_effect_level=SideEffectLevel.PURE,
        )


def test_record_result_writes_result_hash(guard: SideEffectGuard) -> None:
    task = guard.assign_task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="email:bob:xyz",
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
    )
    record = guard.record_result("t1", "a1", "hash-1")
    assert record.recorded is True
    assert record.duplicate is False

    loaded = guard.get_task("t1", "a1")
    assert loaded is not None
    assert loaded.result_hash == "hash-1"


def test_record_result_unknown_task_raises(guard: SideEffectGuard) -> None:
    with pytest.raises(TaskNotFoundError):
        guard.record_result("missing", "a1", "h")


# --- Idempotent_External_Effect → Effectively_Once (R15.2/R15.3/R26.3) ------
def test_guard_idempotent_executes_when_not_completed(guard: SideEffectGuard) -> None:
    task = guard.assign_task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="email:bob:xyz",
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
    )
    decision = guard.guard_idempotent(task)
    assert decision.should_execute is True


def test_guard_idempotent_skips_completed_key_even_without_receipt(
    guard: SideEffectGuard,
) -> None:
    # First attempt completes (writes result_hash).
    guard.assign_task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="email:bob:xyz",
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
    )
    guard.record_result("t1", "a1", "hash-1")

    # A retry (new attempt) for the SAME idempotency_key must skip - even though
    # the previous receipt was "never received" by the retrying worker (R15.3).
    retry = guard.assign_task(
        task_id="t1",
        attempt_id="a2",
        idempotency_key="email:bob:xyz",
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
    )
    decision = guard.guard_idempotent(retry)
    assert decision.should_execute is False
    assert decision.existing_result_hash == "hash-1"


def test_second_completion_for_same_key_is_at_most_once(
    guard: SideEffectGuard,
) -> None:
    guard.assign_task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="email:bob:xyz",
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
    )
    guard.assign_task(
        task_id="t1",
        attempt_id="a2",
        idempotency_key="email:bob:xyz",
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
    )
    first = guard.record_result("t1", "a1", "hash-1")
    second = guard.record_result("t1", "a2", "hash-2")

    assert first.recorded is True
    # ux_side_effect_once blocks a second completion for the same key (R26.3).
    assert second.recorded is False
    assert second.duplicate is True

    # Exactly one row carries the completion marker for the key.
    n = guard._conn.execute(  # noqa: SLF001 - white-box invariant check
        "SELECT COUNT(*) AS n FROM tasks "
        "WHERE idempotency_key = 'email:bob:xyz' AND result_hash IS NOT NULL"
    ).fetchone()["n"]
    assert n == 1


# --- Internal_State → Exactly_Once_State_Transition (R26.1 / R26.2) ---------
def test_exactly_once_transition_applies_on_matching_precondition(
    guard: SideEffectGuard,
) -> None:
    guard.assign_task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="k1",
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        side_effect_level=SideEffectLevel.PURE,
        state=TaskState.PENDING,
    )
    result = guard.exactly_once_transition(
        "t1", "a1", expected_from=TaskState.PENDING, to_state=TaskState.RUNNING
    )
    assert result.applied is True
    assert result.rejected is False
    assert result.current_state == TaskState.RUNNING.value
    assert guard.get_task("t1", "a1").state is TaskState.RUNNING


def test_duplicate_transition_takes_effect_exactly_once(
    guard: SideEffectGuard,
) -> None:
    guard.assign_task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="k1",
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        side_effect_level=SideEffectLevel.PURE,
        state=TaskState.PENDING,
    )
    first = guard.exactly_once_transition(
        "t1", "a1", expected_from=TaskState.PENDING, to_state=TaskState.RUNNING
    )
    # A duplicate of the SAME logical transition no longer matches PENDING.
    second = guard.exactly_once_transition(
        "t1", "a1", expected_from=TaskState.PENDING, to_state=TaskState.RUNNING
    )
    assert first.applied is True
    assert second.applied is False
    assert second.rejected is True
    # State took effect exactly once and is preserved.
    assert guard.get_task("t1", "a1").state is TaskState.RUNNING
    # Exactly one rejection event was recorded.
    assert _count_events(guard._conn, EventType.STATE_TRANSITION_REJECTED) == 1  # noqa: SLF001


def test_mismatched_precondition_rejected_and_state_preserved(
    guard: SideEffectGuard,
) -> None:
    guard.assign_task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="k1",
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        side_effect_level=SideEffectLevel.PURE,
        state=TaskState.PENDING,
    )
    result = guard.exactly_once_transition(
        "t1",
        "a1",
        expected_from=TaskState.RUNNING,  # wrong precondition
        to_state=TaskState.DEGRADED_RUNNING,
    )
    assert result.applied is False
    assert result.rejected is True
    assert result.rejection_event_id is not None
    # Original state preserved (R26.2).
    assert guard.get_task("t1", "a1").state is TaskState.PENDING

    event = EventStore(guard._conn).get(result.rejection_event_id)  # noqa: SLF001
    assert event is not None
    assert event.event_type is EventType.STATE_TRANSITION_REJECTED
    assert event.payload_json["actual_current"] == TaskState.PENDING.value
    assert event.payload_json["expected_from"] == TaskState.RUNNING.value


def test_transition_unknown_task_raises(guard: SideEffectGuard) -> None:
    with pytest.raises(TaskNotFoundError):
        guard.exactly_once_transition(
            "missing", "a1", expected_from=TaskState.PENDING, to_state=TaskState.RUNNING
        )


# --- three-tier routing boundary (Req 26) -----------------------------------
def test_route_maps_each_side_effect_class(guard: SideEffectGuard) -> None:
    internal = guard.assign_task(
        task_id="ti",
        attempt_id="a1",
        idempotency_key="ki",
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        side_effect_level=SideEffectLevel.PURE,
    )
    idem = guard.assign_task(
        task_id="td",
        attempt_id="a1",
        idempotency_key="kd",
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        side_effect_level=SideEffectLevel.REVERSIBLE_WRITE,
    )
    nonidem = guard.assign_task(
        task_id="tn",
        attempt_id="a1",
        idempotency_key="kn",
        side_effect_class=SideEffectClass.NON_IDEMPOTENT_EXTERNAL,
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
    )

    r_internal = guard.route(internal)
    assert r_internal.semantics is SideEffectSemantics.EXACTLY_ONCE_STATE_TRANSITION
    assert r_internal.requires_outbox is False

    r_idem = guard.route(idem)
    assert r_idem.semantics is SideEffectSemantics.EFFECTIVELY_ONCE
    assert r_idem.idempotency_decision is not None
    assert r_idem.idempotency_decision.should_execute is True

    # Non_Idempotent is deferred to the three-phase outbox (task 3.6).
    r_non = guard.route(nonidem)
    assert r_non.semantics is SideEffectSemantics.INTENT_DISPATCH_RECONCILE
    assert r_non.requires_outbox is True


# --- deterministic key / hash helpers ---------------------------------------
def test_derive_idempotency_key_is_stable_and_order_independent() -> None:
    k1 = derive_idempotency_key("experiment", {"a": 1, "b": 2})
    k2 = derive_idempotency_key("experiment", {"b": 2, "a": 1})
    assert k1 == k2
    assert k1.startswith("experiment:")
    assert derive_idempotency_key("experiment", {"a": 1}) != k1


def test_compute_result_hash_is_deterministic() -> None:
    assert compute_result_hash({"x": 1}) == compute_result_hash({"x": 1})
    assert compute_result_hash({"x": 1}) != compute_result_hash({"x": 2})
