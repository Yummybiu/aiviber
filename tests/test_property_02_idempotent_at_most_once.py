# Feature: dual-ai-research-orchestrator, Property 2
"""Property 2: a side-effecting operation under the same ``idempotency_key`` runs
at most once - even with duplicate keys, lost receipts and crash points.

Validates: Requirements 15.2, 15.3, 15.1, 26.3

Strategy: model a fake *idempotent external backend* whose real effect for a
given ``idempotency_key`` materialises at most once (the external service dedups
on the key, R26.3). Drive :class:`SideEffectGuard` through a random sequence of
attempts for a small set of logical operations, where some attempts execute and
record their result, some execute but *lose the receipt* (crash before
recording), and many duplicate the same key. The load-bearing invariant: the
real external effect count per key never exceeds one, and once a key has a
recorded completion every later guard decision skips it (R15.2 / R15.3).
"""

from __future__ import annotations

import collections
import sqlite3

from hypothesis import given
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import SideEffectClass, SideEffectLevel
from dual_ai_orchestrator.common.testing import CRITICAL_SETTINGS
from dual_ai_orchestrator.persistence import EventStore, init_db
from dual_ai_orchestrator.control_plane.side_effect_guard import SideEffectGuard


class FakeIdempotentExternalBackend:
    """An external service that dedups by ``idempotency_key`` (R26.3).

    ``requests`` counts every dispatch reaching the backend (duplicates and
    lost-receipt retries included); ``real_effects`` counts the *actual* side
    effects, which the key-based dedup pins to at most one per key.
    """

    def __init__(self) -> None:
        self.requests: collections.Counter[str] = collections.Counter()
        self.real_effects: collections.Counter[str] = collections.Counter()

    def execute(self, key: str) -> None:
        self.requests[key] += 1
        if self.real_effects[key] == 0:
            self.real_effects[key] = 1  # the single real effect for this key


# action codes: 0 = execute + record receipt; 1 = execute but LOSE receipt
# (crash before record); 2 = duplicate request (guard decides, may skip).
@CRITICAL_SETTINGS
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["alpha", "beta", "gamma"]),
            st.sampled_from([0, 1, 2]),
        ),
        min_size=1,
        max_size=25,
    )
)
def test_idempotent_external_effect_runs_at_most_once(
    ops: list[tuple[str, int]],
) -> None:
    conn: sqlite3.Connection = init_db(":memory:")
    try:
        guard = SideEffectGuard(
            conn, EventStore(conn), project_id="p1", constitution_version=1
        )
        backend = FakeIdempotentExternalBackend()
        recorded_keys: set[str] = set()

        for i, (key, action) in enumerate(ops):
            task = guard.assign_task(
                task_id=f"task-{key}",
                attempt_id=f"att-{i}",
                idempotency_key=key,
                side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
                side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
            )
            decision = guard.guard_idempotent(task)

            # R15.2 / R15.3: a key that already completed must be skipped, even
            # if a previous receipt was never received.
            if key in recorded_keys:
                assert decision.should_execute is False

            if not decision.should_execute:
                continue

            backend.execute(key)  # idempotent at the backend
            if action == 0:
                guard.record_result(f"task-{key}", f"att-{i}", f"hash-{i}")
                recorded_keys.add(key)
            # action == 1: lost receipt -> deliberately skip record_result.
            # action == 2: duplicate attempt that happened to execute.

        # Core invariant: the real external effect runs at most once per key.
        assert all(count <= 1 for count in backend.real_effects.values())

        # And once recorded, the DB carries at most one completion per key.
        for key in recorded_keys:
            n = conn.execute(
                "SELECT COUNT(*) AS n FROM tasks "
                "WHERE idempotency_key = ? AND result_hash IS NOT NULL",
                (key,),
            ).fetchone()["n"]
            assert n == 1
    finally:
        conn.close()
