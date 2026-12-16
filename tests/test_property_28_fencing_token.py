"""Property 28: stale fencing tokens cannot commit; tokens strictly increase (task 5.3).

# Feature: dual-ai-research-orchestrator, Property 28

**Validates: Requirements 28.1, 28.3, 28.4, 28.6**

A random sequence of lease re-acquisitions (each preceded by expiring the
incumbent) and commit attempts by **multiple workers - including zombie workers
holding superseded tokens** - is driven against a real :class:`LeaseManager`.
The property asserts:

* every newly issued fencing token is **strictly greater** than every token ever
  issued for the task (monotonic, by exactly +1) (R28.1 / R28.6);
* a commit is accepted **iff** the submitter holds the task's current latest,
  still-valid token (R28.3 / R28.4);
* any stale/superseded token (a zombie worker's) is **rejected**, never applied
  as valid state, and recorded as a stale result pending adjudication (R28.4).

Workers are fake ids; no Provider SDK / AI judgement is involved.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.control_plane import LeaseManager
from dual_ai_orchestrator.persistence import EventStore, init_db

_BASE = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
_TASK = "task-1"
_TTL = 1000.0

_op = st.one_of(
    st.tuples(st.just("acquire"), st.just(0)),
    st.tuples(st.just("commit"), st.integers(min_value=0, max_value=64)),
)


@settings(max_examples=100)
@given(ops=st.lists(_op, min_size=1, max_size=40))
def test_stale_tokens_rejected_and_tokens_monotonic(
    ops: list[tuple[str, int]], tmp_path_factory
) -> None:
    db_path = tmp_path_factory.mktemp("fence") / "orchestrator.db"
    conn = init_db(db_path)
    try:
        manager = LeaseManager(conn, EventStore(conn), project_id="p1")
        now = _BASE
        worker_seq = 0
        issued: list[int] = []
        current_token: int | None = None  # latest valid token

        for op, picker in ops:
            if op == "acquire":
                # Expire any incumbent by jumping past its TTL, then re-acquire.
                now = now + timedelta(seconds=_TTL * 5)
                manager.expire_if_stale(_TASK, now=now)
                worker_seq += 1
                lease = manager.acquire(
                    _TASK, f"worker-{worker_seq}", ttl_seconds=_TTL, now=now
                )
                # R28.1 / R28.6: strictly greater than every prior token.
                assert all(lease.fencing_token > t for t in issued)
                if issued:
                    assert lease.fencing_token == max(issued) + 1
                issued.append(lease.fencing_token)
                current_token = lease.fencing_token
            else:  # commit attempt, possibly by a zombie worker
                # Candidate tokens: every issued one plus a never-issued high one
                # so zombie/forged tokens are exercised too.
                candidates = issued + [(max(issued) + 7) if issued else 1]
                token = candidates[picker % len(candidates)]

                outcome = manager.commit_with_token(_TASK, token, {"r": token}, now=now)

                # Accepted iff it is the current latest valid token (R28.3/R28.4).
                expected_accept = current_token is not None and token == current_token
                assert outcome.accepted is expected_accept
                if not expected_accept:
                    assert outcome.recorded_stale is True
                    assert outcome.current_token == current_token
    finally:
        conn.close()
