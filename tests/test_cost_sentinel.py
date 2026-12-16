"""Unit tests for the Budget Reservation lifecycle (spec task 6.1, Req 27).

Covers, against a real on-disk SQLite database:

* :meth:`CostSentinel.reserve` creates a ``reserved`` row + ``MODEL_CALL_RESERVED``
  event and enforces ``committed + reserved <= hard_budget`` (R27.1/27.2/27.3);
* the cap blocks any *new* reservation once reached (R27.4);
* :meth:`CostSentinel.commit` settles at ``actual_cost`` and releases the excess
  (R27.5); :meth:`release` frees the whole amount (R27.6); :meth:`mark_failed`
  records the exception and never silently drops the cost (R27.7);
* every transition lands in the ``cost_ledger`` projection (R27.8);
* the core invariant holds across interleaved reserve/commit/release/failed
  sequences;
* settling a non-open reservation is rejected (no double-settle).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import (
    EventType,
    SideEffectClass,
    SideEffectLevel,
    Task,
    TaskState,
)
from dual_ai_orchestrator.control_plane import (
    BudgetExceededError,
    CostSentinel,
    ReservationNotFoundError,
    ReservationStateError,
)
from dual_ai_orchestrator.persistence import EventStore, init_db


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


def _make_task(task_id: str = "t1") -> Task:
    return Task(
        task_id=task_id,
        attempt_id="a1",
        idempotency_key=f"idem-{task_id}",
        side_effect_level=SideEffectLevel.PURE,
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        state=TaskState.RUNNING,
    )


def _sentinel(
    db: sqlite3.Connection, store: EventStore, *, hard_budget: float
) -> CostSentinel:
    return CostSentinel(
        db,
        store,
        project_id="p1",
        hard_budget=hard_budget,
        constitution_version=1,
        clock=lambda: datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
    )


# --- reserve ----------------------------------------------------------------
def test_reserve_creates_reserved_row_and_event(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    res = cs.reserve(_make_task(), 30.0, provider="openai", model="gpt-x")

    assert res.status == "reserved"
    assert res.estimated_upper_bound == 30.0
    assert res.actual_cost is None

    fetched = cs.get(res.reservation_id)
    assert fetched is not None and fetched.status == "reserved"

    totals = cs.totals()
    assert totals.reserved == 30.0
    assert totals.committed == 0.0

    rows = db.execute(
        "SELECT payload_json FROM cost_ledger WHERE event_id IN "
        "(SELECT event_id FROM events WHERE event_type = ?)",
        (EventType.MODEL_CALL_RESERVED.value,),
    ).fetchall()
    assert len(rows) == 1


def test_reserve_up_to_exactly_hard_budget_allowed(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    cs.reserve(_make_task("t1"), 60.0, provider="p", model="m")
    cs.reserve(_make_task("t2"), 40.0, provider="p", model="m")  # exactly 100
    assert cs.totals().used == pytest.approx(100.0)


def test_reserve_over_hard_budget_rejected_and_nothing_written(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    cs.reserve(_make_task("t1"), 80.0, provider="p", model="m")

    with pytest.raises(BudgetExceededError):
        cs.reserve(_make_task("t2"), 30.0, provider="p", model="m")  # 80+30 > 100

    # The refused reservation left no row and no event (R27.3).
    assert db.execute("SELECT COUNT(*) FROM budget_reservations").fetchone()[0] == 1
    reserved_events = db.execute(
        "SELECT COUNT(*) FROM events WHERE event_type = ?",
        (EventType.MODEL_CALL_RESERVED.value,),
    ).fetchone()[0]
    assert reserved_events == 1
    assert cs.totals().reserved == 80.0


def test_reserve_blocked_once_cap_reached(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=50.0)
    cs.reserve(_make_task("t1"), 50.0, provider="p", model="m")  # cap reached

    # R27.4: at the cap, even a tiny new reservation is refused.
    with pytest.raises(BudgetExceededError):
        cs.reserve(_make_task("t2"), 0.01, provider="p", model="m")


def test_reserve_negative_estimate_rejected(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    with pytest.raises(ValueError):
        cs.reserve(_make_task(), -1.0, provider="p", model="m")


# --- commit (R27.5) ---------------------------------------------------------
def test_commit_settles_and_releases_excess(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    res = cs.reserve(_make_task(), 40.0, provider="p", model="m")

    committed = cs.commit(res.reservation_id, 25.0)
    assert committed.status == "committed"
    assert committed.actual_cost == 25.0

    totals = cs.totals()
    assert totals.committed == 25.0  # actual cost counted
    assert totals.reserved == 0.0  # excess (40-25) released

    # Settlement projected into the cost_ledger with the right discriminator.
    payload = db.execute(
        "SELECT payload_json FROM events WHERE event_type = ?",
        (EventType.MODEL_CALL_SETTLED.value,),
    ).fetchone()[0]
    assert '"settlement": "committed"' in payload
    assert '"released_excess": 15.0' in payload


def test_commit_frees_budget_for_new_reservation(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    res = cs.reserve(_make_task("t1"), 90.0, provider="p", model="m")
    cs.commit(res.reservation_id, 10.0)  # frees 80 of headroom
    # Now there is room again for a sizeable reservation.
    cs.reserve(_make_task("t2"), 85.0, provider="p", model="m")
    assert cs.totals().used == pytest.approx(95.0)


def test_commit_negative_cost_rejected(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    res = cs.reserve(_make_task(), 40.0, provider="p", model="m")
    with pytest.raises(ValueError):
        cs.commit(res.reservation_id, -5.0)


# --- release (R27.6) --------------------------------------------------------
def test_release_frees_whole_reservation(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    res = cs.reserve(_make_task(), 40.0, provider="p", model="m")

    released = cs.release(res.reservation_id)
    assert released.status == "released"

    totals = cs.totals()
    assert totals.reserved == 0.0
    assert totals.committed == 0.0  # released contributes nothing

    payload = db.execute(
        "SELECT payload_json FROM events WHERE event_type = ?",
        (EventType.MODEL_CALL_SETTLED.value,),
    ).fetchone()[0]
    assert '"settlement": "released"' in payload


# --- mark_failed (R27.7) ----------------------------------------------------
def test_mark_failed_keeps_cost_when_unknown(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    res = cs.reserve(_make_task(), 40.0, provider="p", model="m")

    failed = cs.mark_failed(res.reservation_id, error="timeout_during_settle")
    assert failed.status == "failed"

    # Cost is not silently dropped: unknown actual -> charged at the estimate.
    totals = cs.totals()
    assert totals.committed == 40.0
    assert totals.reserved == 0.0


def test_mark_failed_keeps_known_actual_cost(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    res = cs.reserve(_make_task(), 40.0, provider="p", model="m")

    cs.mark_failed(res.reservation_id, actual_cost=12.0)
    assert cs.totals().committed == 12.0

    payload = db.execute(
        "SELECT payload_json FROM events WHERE event_type = ?",
        (EventType.MODEL_CALL_SETTLED.value,),
    ).fetchone()[0]
    assert '"settlement": "failed"' in payload
    assert '"charged_to_budget": 12.0' in payload


# --- double-settle guard ----------------------------------------------------
def test_cannot_settle_unknown_reservation(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    with pytest.raises(ReservationNotFoundError):
        cs.commit("does-not-exist", 1.0)


def test_cannot_double_settle(db: sqlite3.Connection, store: EventStore) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    res = cs.reserve(_make_task(), 40.0, provider="p", model="m")
    cs.commit(res.reservation_id, 25.0)

    with pytest.raises(ReservationStateError):
        cs.release(res.reservation_id)
    with pytest.raises(ReservationStateError):
        cs.commit(res.reservation_id, 5.0)
    with pytest.raises(ReservationStateError):
        cs.mark_failed(res.reservation_id)


def test_connection_usable_after_rejected_reserve(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=50.0)
    cs.reserve(_make_task("t1"), 50.0, provider="p", model="m")
    with pytest.raises(BudgetExceededError):
        cs.reserve(_make_task("t2"), 10.0, provider="p", model="m")
    # After rollback the connection still works: release frees room, reserve ok.
    res = cs.reserve(_make_task("t3"), 0.0, provider="p", model="m")
    assert res.status == "reserved"


# --- core invariant across an interleaved sequence (R27.2) ------------------
def test_core_invariant_holds_across_sequence(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)

    def assert_invariant() -> None:
        assert cs.totals().used <= cs.hard_budget + 1e-9

    r1 = cs.reserve(_make_task("t1"), 30.0, provider="p", model="m")
    assert_invariant()
    r2 = cs.reserve(_make_task("t2"), 40.0, provider="p", model="m")
    assert_invariant()
    cs.commit(r1.reservation_id, 20.0)
    assert_invariant()
    cs.release(r2.reservation_id)
    assert_invariant()
    r3 = cs.reserve(_make_task("t3"), 50.0, provider="p", model="m")
    assert_invariant()
    cs.mark_failed(r3.reservation_id)
    assert_invariant()

    # committed = 20 (r1) + 50 (r3 failed, charged at estimate); reserved = 0.
    totals = cs.totals()
    assert totals.committed == pytest.approx(70.0)
    assert totals.reserved == 0.0


def test_all_transitions_land_in_cost_ledger(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    r1 = cs.reserve(_make_task("t1"), 10.0, provider="p", model="m")
    r2 = cs.reserve(_make_task("t2"), 10.0, provider="p", model="m")
    r3 = cs.reserve(_make_task("t3"), 10.0, provider="p", model="m")
    cs.commit(r1.reservation_id, 5.0)
    cs.release(r2.reservation_id)
    cs.mark_failed(r3.reservation_id)

    # 3 reserved + 3 settled events all project into the cost_ledger view.
    count = db.execute("SELECT COUNT(*) FROM cost_ledger").fetchone()[0]
    assert count == 6
