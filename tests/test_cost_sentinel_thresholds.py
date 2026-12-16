"""Unit tests for budget threshold monitoring & disposition (spec task 6.3).

Covers, against a real on-disk SQLite database, R17.1-17.4 / R17.9:

* three independent budget limits (monthly / project / daily), thresholds
  computed **relative to each limit** (R17.1);
* 70% -> WARNING + User prompt (R17.2); 90% -> DEGRADED_RUNNING disposition
  (R17.3); 100% -> hard_stop + pause Work_Session + escalate to Human (R17.4);
* after hard_stop, :meth:`CostSentinel.reserve` refuses every call so no further
  billable call is initiated (R17.4 <-> Req 27 reserve linkage);
* every disposition is written to the unified event stream and projects into the
  Cost_Ledger (R17.9);
* dispositions are edge-triggered (no duplicate firing on repeated calls);
* task 6.1 behaviour is untouched when no Budget is configured.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import (
    Budget,
    EventType,
    SideEffectClass,
    SideEffectLevel,
    Task,
    TaskState,
)
from dual_ai_orchestrator.control_plane import (
    BudgetActionLevel,
    BudgetHardStopError,
    BudgetLimitType,
    CostSentinel,
    RecordingBudgetDispositionSink,
)
from dual_ai_orchestrator.persistence import EventStore, init_db

_FIXED_NOW = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)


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
    db: sqlite3.Connection,
    store: EventStore,
    *,
    hard_budget: float = 1_000.0,
    budget: Budget | None = None,
    sink: RecordingBudgetDispositionSink | None = None,
    now: datetime = _FIXED_NOW,
) -> CostSentinel:
    return CostSentinel(
        db,
        store,
        project_id="p1",
        hard_budget=hard_budget,
        budget=budget,
        disposition_sink=sink,
        constitution_version=1,
        clock=lambda: now,
    )


def _budget(*, monthly=1000.0, project=1000.0, daily=1000.0, hard=1000.0) -> Budget:
    return Budget(
        monthly_limit=monthly,
        project_limit=project,
        daily_limit=daily,
        hard_budget=hard,
    )


def _consume(cs: CostSentinel, amount: float, task_id: str) -> None:
    """Commit a settled cost so it counts as cumulative consumption."""
    res = cs.reserve(_make_task(task_id), amount, provider="p", model="m")
    cs.commit(res.reservation_id, amount)


# --- no budget configured: monitor inert, task 6.1 intact -------------------
def test_check_thresholds_inert_without_budget(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)  # no Budget
    cs.reserve(_make_task(), 90.0, provider="p", model="m")
    assert cs.check_thresholds() == []


def test_reserve_unaffected_without_budget(
    db: sqlite3.Connection, store: EventStore
) -> None:
    # Mirrors a task 6.1 scenario: hard_budget gate still the only constraint.
    cs = _sentinel(db, store, hard_budget=100.0)
    cs.reserve(_make_task("t1"), 100.0, provider="p", model="m")
    # No budget -> no hard_stop linkage; refusal comes purely from hard_budget.
    from dual_ai_orchestrator.control_plane import BudgetExceededError

    with pytest.raises(BudgetExceededError):
        cs.reserve(_make_task("t2"), 1.0, provider="p", model="m")


# --- 70% warning (R17.2) ----------------------------------------------------
def test_warning_at_seventy_percent(
    db: sqlite3.Connection, store: EventStore
) -> None:
    sink = RecordingBudgetDispositionSink()
    cs = _sentinel(db, store, budget=_budget(project=100.0), sink=sink)
    _consume(cs, 70.0, "t1")

    actions = cs.check_thresholds()
    project_actions = [a for a in actions if a.limit_type is BudgetLimitType.PROJECT]
    assert len(project_actions) == 1
    assert project_actions[0].level is BudgetActionLevel.WARNING
    assert len(sink.warnings) == 1
    assert not sink.degradations and not sink.pauses and not sink.escalations


# --- 90% degraded (R17.3) ---------------------------------------------------
def test_degraded_at_ninety_percent(
    db: sqlite3.Connection, store: EventStore
) -> None:
    sink = RecordingBudgetDispositionSink()
    cs = _sentinel(db, store, budget=_budget(project=100.0), sink=sink)
    _consume(cs, 90.0, "t1")

    actions = cs.check_thresholds()
    proj = [a for a in actions if a.limit_type is BudgetLimitType.PROJECT][0]
    assert proj.level is BudgetActionLevel.DEGRADED
    assert len(sink.degradations) == 1
    assert not sink.pauses and not sink.escalations


# --- 100% hard_stop (R17.4) -------------------------------------------------
def test_hard_stop_at_hundred_percent_pauses_and_escalates(
    db: sqlite3.Connection, store: EventStore
) -> None:
    sink = RecordingBudgetDispositionSink()
    cs = _sentinel(db, store, budget=_budget(project=100.0), sink=sink)
    _consume(cs, 100.0, "t1")

    actions = cs.check_thresholds()
    proj = [a for a in actions if a.limit_type is BudgetLimitType.PROJECT][0]
    assert proj.level is BudgetActionLevel.HARD_STOP
    assert len(sink.pauses) == 1
    assert len(sink.escalations) == 1


# --- after hard_stop no further billable call (R17.4 <-> Req 27) ------------
def test_reserve_refused_after_hard_stop(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, budget=_budget(project=100.0))
    _consume(cs, 100.0, "t1")  # project limit reached
    cs.check_thresholds()

    with pytest.raises(BudgetHardStopError) as exc:
        cs.reserve(_make_task("t2"), 1.0, provider="p", model="m")
    assert exc.value.limit_type is BudgetLimitType.PROJECT
    # No new reservation row was created.
    assert db.execute(
        "SELECT COUNT(*) FROM budget_reservations WHERE status = 'reserved'"
    ).fetchone()[0] == 0


def test_reserve_refused_after_hard_stop_even_without_check(
    db: sqlite3.Connection, store: EventStore
) -> None:
    # The reserve gate reads consumption directly, so hard_stop holds even if
    # check_thresholds was never called (and across fresh instances).
    cs = _sentinel(db, store, budget=_budget(daily=50.0))
    _consume(cs, 50.0, "t1")

    fresh = _sentinel(db, store, budget=_budget(daily=50.0))
    with pytest.raises(BudgetHardStopError):
        fresh.reserve(_make_task("t2"), 0.01, provider="p", model="m")


# --- thresholds are per-limit (R17.1) ---------------------------------------
def test_thresholds_relative_to_each_limit(
    db: sqlite3.Connection, store: EventStore
) -> None:
    # 80 consumed: 80% of daily(100) -> WARNING; 100% of monthly(80) -> HARD_STOP;
    # 40% of project(200) -> nothing.
    sink = RecordingBudgetDispositionSink()
    cs = _sentinel(
        db,
        store,
        budget=_budget(monthly=80.0, project=200.0, daily=100.0),
        sink=sink,
    )
    _consume(cs, 80.0, "t1")

    actions = {a.limit_type: a for a in cs.check_thresholds()}
    assert actions[BudgetLimitType.DAILY].level is BudgetActionLevel.WARNING
    assert actions[BudgetLimitType.MONTHLY].level is BudgetActionLevel.HARD_STOP
    assert BudgetLimitType.PROJECT not in actions  # below 70%


# --- disposition recorded to event stream / Cost_Ledger (R17.9) -------------
def test_disposition_projects_into_cost_ledger(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, budget=_budget(project=100.0))
    _consume(cs, 90.0, "t1")
    cs.check_thresholds()

    crossed = db.execute(
        "SELECT payload_json FROM events WHERE event_type = ?",
        (EventType.BUDGET_THRESHOLD_CROSSED.value,),
    ).fetchall()
    assert len(crossed) == 1
    assert '"level": "degraded"' in crossed[0][0]

    # The threshold event is visible through the Cost_Ledger projection (R17.9).
    in_ledger = db.execute(
        "SELECT COUNT(*) FROM cost_ledger WHERE event_id IN "
        "(SELECT event_id FROM events WHERE event_type = ?)",
        (EventType.BUDGET_THRESHOLD_CROSSED.value,),
    ).fetchone()[0]
    assert in_ledger == 1


# --- edge-triggering: no duplicate dispositions on repeated calls -----------
def test_dispositions_edge_triggered(
    db: sqlite3.Connection, store: EventStore
) -> None:
    sink = RecordingBudgetDispositionSink()
    cs = _sentinel(db, store, budget=_budget(project=100.0), sink=sink)
    _consume(cs, 75.0, "t1")

    cs.check_thresholds()
    cs.check_thresholds()
    cs.check_thresholds()

    # Warning fired exactly once despite three checks, one event recorded.
    assert len(sink.warnings) == 1
    crossed = db.execute(
        "SELECT COUNT(*) FROM events WHERE event_type = ?",
        (EventType.BUDGET_THRESHOLD_CROSSED.value,),
    ).fetchone()[0]
    assert crossed == 1


def test_escalating_levels_fire_once_each(
    db: sqlite3.Connection, store: EventStore
) -> None:
    sink = RecordingBudgetDispositionSink()
    cs = _sentinel(db, store, budget=_budget(project=100.0), sink=sink)

    _consume(cs, 70.0, "t1")
    cs.check_thresholds()  # WARNING
    _consume(cs, 20.0, "t2")  # now 90
    cs.check_thresholds()  # DEGRADED
    _consume(cs, 10.0, "t3")  # now 100
    cs.check_thresholds()  # HARD_STOP

    assert len(sink.warnings) == 1
    assert len(sink.degradations) == 1
    assert len(sink.pauses) == 1
    assert len(sink.escalations) == 1
    # One event per distinct level reached.
    crossed = db.execute(
        "SELECT COUNT(*) FROM events WHERE event_type = ?",
        (EventType.BUDGET_THRESHOLD_CROSSED.value,),
    ).fetchone()[0]
    assert crossed == 3


# --- monthly / daily windowing ----------------------------------------------
def test_daily_window_excludes_prior_day(
    db: sqlite3.Connection, store: EventStore
) -> None:
    # A cost incurred yesterday should not count against today's daily limit,
    # but still counts against the all-time project limit.
    yesterday = datetime(2024, 6, 14, 9, 0, 0, tzinfo=timezone.utc)
    cs_prev = _sentinel(db, store, budget=_budget(daily=100.0), now=yesterday)
    _consume(cs_prev, 100.0, "t-prev")

    cs = _sentinel(db, store, budget=_budget(daily=100.0, project=1000.0))
    actions = {a.limit_type: a for a in cs.check_thresholds()}
    # Daily window (today) sees nothing yet.
    assert BudgetLimitType.DAILY not in actions

    # Today's reserve still allowed (daily not at hard_stop).
    res = cs.reserve(_make_task("t-today"), 10.0, provider="p", model="m")
    assert res.status == "reserved"


def test_monthly_window_excludes_prior_month(
    db: sqlite3.Connection, store: EventStore
) -> None:
    last_month = datetime(2024, 5, 20, 9, 0, 0, tzinfo=timezone.utc)
    cs_prev = _sentinel(db, store, budget=_budget(monthly=100.0), now=last_month)
    _consume(cs_prev, 100.0, "t-prev")

    cs = _sentinel(db, store, budget=_budget(monthly=100.0))
    actions = {a.limit_type: a for a in cs.check_thresholds()}
    assert BudgetLimitType.MONTHLY not in actions


# --- project_id parity / mismatch -------------------------------------------
def test_check_thresholds_rejects_foreign_project(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store, budget=_budget())
    with pytest.raises(ValueError):
        cs.check_thresholds("other-project")
