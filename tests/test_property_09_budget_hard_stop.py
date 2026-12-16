"""Property 9: budget hard_stop at 100% halts all billable calls (spec task 6.4).

# Feature: dual-ai-research-orchestrator, Property 9

**Validates: Requirements 17.2, 17.3, 17.4**

A random consumption trajectory is replayed against a real :class:`CostSentinel`
configured with a project budget limit. Each spend is a billable call: it is
*initiated* only when :meth:`CostSentinel.reserve` admits it. A
:class:`_FakeBillingBackend` counts every initiated call. The property asserts:

* once cumulative consumption reaches 100% of the limit, **every** subsequent
  reserve is refused (:class:`BudgetHardStopError`) so **no further billable
  call is initiated** (R17.4) - the billing counter stops growing;
* a call is only ever initiated while the budget is below the hard_stop
  threshold;
* when the trajectory reaches 100%, the hard_stop disposition fires (the
  Work_Session is paused and the incident escalated to a human), realising the
  70% / 90% / 100% threshold action ladder (R17.2 / R17.3 / R17.4).

The billing backend is a mock counter; no Provider SDK / AI judgement is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import (
    Budget,
    SideEffectClass,
    SideEffectLevel,
    Task,
    TaskState,
)
from dual_ai_orchestrator.control_plane import (
    BudgetExceededError,
    BudgetHardStopError,
    CostSentinel,
    RecordingBudgetDispositionSink,
)
from dual_ai_orchestrator.persistence import EventStore, init_db

_FIXED_NOW = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
_EPS = 1e-9


@dataclass
class _FakeBillingBackend:
    """A mock billing backend that counts every initiated billable call."""

    calls: int = 0
    charged: float = field(default=0.0)

    def charge(self, amount: float) -> None:
        self.calls += 1
        self.charged += amount


def _make_task(task_id: str) -> Task:
    return Task(
        task_id=task_id,
        attempt_id="a1",
        idempotency_key=f"idem-{task_id}",
        side_effect_level=SideEffectLevel.PURE,
        side_effect_class=SideEffectClass.INTERNAL_STATE,
        state=TaskState.RUNNING,
    )


@settings(max_examples=100)
@given(
    limit=st.integers(min_value=50, max_value=200),
    costs=st.lists(
        st.integers(min_value=0, max_value=80), min_size=1, max_size=40
    ),
)
def test_hard_stop_halts_all_billable_calls(
    limit: int, costs: list[int], tmp_path_factory
) -> None:
    db_path = tmp_path_factory.mktemp("hardstop") / "orchestrator.db"
    conn = init_db(db_path)
    try:
        sink = RecordingBudgetDispositionSink()
        budget = Budget(
            monthly_limit=0.0,  # unset (only the project limit drives this test)
            project_limit=float(limit),
            daily_limit=0.0,
            hard_budget=10_000_000.0,  # large: the reservation cap never blocks
        )
        cs = CostSentinel(
            conn,
            EventStore(conn),
            project_id="p1",
            hard_budget=10_000_000.0,
            budget=budget,
            disposition_sink=sink,
            clock=lambda: _FIXED_NOW,
        )
        billing = _FakeBillingBackend()
        seq = 0
        hard_stop_seen = False

        for cost in costs:
            seq += 1
            committed_before = cs.totals().committed
            already_stopped = committed_before / limit >= 1.0 - _EPS

            try:
                res = cs.reserve(
                    _make_task(f"t{seq}"), float(cost), provider="p", model="m"
                )
            except BudgetHardStopError:
                # Refused precisely because the limit was already reached (R17.4).
                assert already_stopped
                hard_stop_seen = True
                continue
            except BudgetExceededError:  # pragma: no cover - cap is huge here
                continue

            # A billable call is initiated only below the hard_stop threshold.
            assert not already_stopped
            billing.charge(float(cost))
            cs.commit(res.reservation_id, float(cost))
            cs.check_thresholds()

        final_ratio = cs.totals().committed / limit
        if final_ratio >= 1.0 - _EPS:
            # Reaching 100% must have triggered the hard_stop disposition (R17.4).
            assert len(sink.pauses) >= 1
            assert len(sink.escalations) >= 1
            # And any further reserve attempt is now refused.
            try:
                cs.reserve(_make_task("after"), 1.0, provider="p", model="m")
                raised = False
            except BudgetHardStopError:
                raised = True
            assert raised
        else:
            # Never reached hard_stop -> no pause/escalation fired.
            assert not sink.pauses
            assert not sink.escalations
        # hard_stop_seen is incidental; the per-step invariant already proves
        # no call is initiated once the limit is reached.
        _ = hard_stop_seen
    finally:
        conn.close()
