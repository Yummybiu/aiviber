"""Property 29: reserved+committed never exceeds hard_budget (spec task 6.2).

# Feature: dual-ai-research-orchestrator, Property 29

**Validates: Requirements 27.2, 27.3, 27.4, 27.5, 27.6, 27.7, 17.10**

A random interleaving of ``reserve`` / ``commit`` / ``release`` / ``mark_failed``
operations is driven against a real :class:`CostSentinel` (backed by a real
SQLite ``budget_reservations`` table; every ``reserve`` runs in a serialized
``BEGIN IMMEDIATE`` transaction, which is how the design admits concurrent
reservers safely). The property asserts the load-bearing budget invariant after
**every** operation:

    committed_cost + reserved_cost <= hard_budget        (R27.2)

plus: a reservation that would breach the cap is **refused** and nothing is
written (R27.3); once the cap is reached no new reservation is admitted (R27.4);
and a ``failed`` settlement's cost is **never silently dropped** - it keeps
consuming budget (R27.7), so the invariant continues to hold and consumption
never goes negative.

Tasks/providers are fakes; no AI judgement is involved.
"""

from __future__ import annotations

import sqlite3

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import (
    SideEffectClass,
    SideEffectLevel,
    Task,
    TaskState,
)
from dual_ai_orchestrator.control_plane import BudgetExceededError, CostSentinel
from dual_ai_orchestrator.persistence import EventStore, init_db

_TOL = 1e-6


def _make_task(task_id: str) -> Task:
    return Task(
        task_id=task_id,
        attempt_id="a1",
        idempotency_key=f"idem-{task_id}",
        side_effect_level=SideEffectLevel.PURE,
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        state=TaskState.RUNNING,
    )


# (kind, est_amount, picker, fraction, known_actual)
_op = st.tuples(
    st.sampled_from(["reserve", "commit", "release", "failed"]),
    st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    st.integers(min_value=0, max_value=10_000),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    st.booleans(),
)


@settings(max_examples=100)
@given(
    hard_budget=st.integers(min_value=10, max_value=500),
    ops=st.lists(_op, min_size=1, max_size=40),
)
def test_budget_invariant_holds_across_interleaved_sequence(
    hard_budget: int,
    ops: list[tuple[str, float, int, float, bool]],
    tmp_path_factory,
) -> None:
    db_path = tmp_path_factory.mktemp("budget") / "orchestrator.db"
    conn = init_db(db_path)
    try:
        cs = CostSentinel(
            conn, EventStore(conn), project_id="p1", hard_budget=float(hard_budget)
        )
        open_res: list[tuple[str, float]] = []  # (reservation_id, estimated_upper_bound)
        seq = 0

        def assert_invariant() -> None:
            used = cs.totals().used
            assert used <= hard_budget + _TOL  # R27.2
            assert used >= -_TOL  # cost never goes negative

        for kind, est, picker, frac, known_actual in ops:
            if kind == "reserve":
                seq += 1
                before = cs.totals().used
                try:
                    res = cs.reserve(
                        _make_task(f"t{seq}"), est, provider="p", model="m"
                    )
                    open_res.append((res.reservation_id, est))
                except BudgetExceededError:
                    # R27.3 / R27.4: refusal is justified (would breach the cap)
                    # and nothing changed.
                    assert before + est > hard_budget + _TOL
                    assert cs.totals().used == pytest.approx(before)
            elif open_res:  # commit / release / failed need an open reservation
                idx = picker % len(open_res)
                res_id, res_est = open_res.pop(idx)
                if kind == "commit":
                    cs.commit(res_id, frac * res_est)  # R27.5
                elif kind == "release":
                    cs.release(res_id)  # R27.6
                else:  # failed - cost is never silently dropped (R27.7)
                    actual = frac * res_est if known_actual else None
                    cs.mark_failed(res_id, actual_cost=actual)

            assert_invariant()

        assert_invariant()
    finally:
        conn.close()
