# Feature: dual-ai-research-orchestrator, Property 25
"""Property 25: internal state transitions take effect exactly once.

Validates: Requirements 26.1, 26.2

Strategy: seed a task and drive :class:`SideEffectGuard.exactly_once_transition`
through a random sequence of transition attempts (mixing duplicates, retries and
deliberately wrong preconditions - the deterministic stand-in for concurrent
racers, which serialise on the write lock so only the first wins). A reference
model applies the same transitions with exactly-once semantics; the guard must
agree at every step: a matching precondition advances state once, a mismatched
precondition is rejected with the original state preserved and a
``STATE_TRANSITION_REJECTED`` event appended.
"""

from __future__ import annotations

import sqlite3

from hypothesis import given
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import (
    EventType,
    SideEffectClass,
    SideEffectLevel,
    TaskState,
)
from dual_ai_orchestrator.common.testing import CRITICAL_SETTINGS
from dual_ai_orchestrator.persistence import EventStore, init_db
from dual_ai_orchestrator.control_plane.side_effect_guard import SideEffectGuard

# A small state space so both matching and mismatching preconditions occur often.
_STATES = [
    TaskState.PENDING,
    TaskState.RUNNING,
    TaskState.DEGRADED_RUNNING,
    TaskState.RECOVERING,
]
_TRANSITIONS = st.tuples(st.sampled_from(_STATES), st.sampled_from(_STATES))


@CRITICAL_SETTINGS
@given(transitions=st.lists(_TRANSITIONS, min_size=1, max_size=25))
def test_internal_state_transition_takes_effect_exactly_once(
    transitions: list[tuple[TaskState, TaskState]],
) -> None:
    conn: sqlite3.Connection = init_db(":memory:")
    try:
        guard = SideEffectGuard(
            conn, EventStore(conn), project_id="p1", constitution_version=1
        )
        guard.assign_task(
            task_id="t1",
            attempt_id="a1",
            idempotency_key="k1",
            side_effect_class=SideEffectClass.INTERNAL_STATE,
            side_effect_level=SideEffectLevel.PURE,
            state=TaskState.PENDING,
        )

        model_state = TaskState.PENDING
        rejections = 0
        for expected_from, to_state in transitions:
            result = guard.exactly_once_transition(
                "t1", "a1", expected_from=expected_from, to_state=to_state
            )

            if model_state == expected_from:
                # Precondition matched: the logical transition applies once.
                assert result.applied is True
                assert result.rejected is False
                model_state = to_state
            else:
                # Mismatch (incl. a duplicate of an already-applied transition):
                # rejected, original state preserved, rejection event recorded.
                assert result.applied is False
                assert result.rejected is True
                assert result.rejection_event_id is not None
                rejections += 1

            assert result.current_state == model_state.value
            assert guard.get_task("t1", "a1").state is model_state

        # Exactly one rejection event per rejected attempt (R26.2).
        n = conn.execute(
            "SELECT COUNT(*) AS n FROM events WHERE event_type = ?",
            (EventType.STATE_TRANSITION_REJECTED.value,),
        ).fetchone()["n"]
        assert n == rejections
    finally:
        conn.close()
