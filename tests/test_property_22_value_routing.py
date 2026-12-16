"""Property 22: value-aware routing is a deterministic mapping (spec task 6.6).

# Feature: dual-ai-research-orchestrator, Property 22

**Validates: Requirements 17.5, 17.6, 17.7, 17.8, 17.9**

For a random task value/risk tier, :meth:`CostSentinel.route` is asserted to be a
pure, deterministic mapping onto the correct routing target and to record the
disposition into the Cost_Ledger:

* ``LOW_VALUE`` -> lower-cost model (R17.5);
* ``HIGH_VALUE`` -> stronger model (R17.6);
* ``HIGH_RISK_REVIEW`` -> a model **heterogeneous** with the Executor (a
  different model family) (R17.7);
* ``RULE_AUTOMATABLE`` -> the rule system with ``uses_llm = False`` so **no LLM
  call is initiated** (R17.8);
* every routing decision is recorded as a ``MODEL_ROUTED`` event that projects
  into the read-only Cost_Ledger view (R17.9);
* the same tier always yields an identical target (determinism).

Tasks are fakes; routing never consults an AI - the tier is the deterministic
input.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import (
    EventType,
    SideEffectClass,
    SideEffectLevel,
    Task,
    TaskState,
)
from dual_ai_orchestrator.control_plane import (
    DEFAULT_ROUTING_POLICY,
    CostSentinel,
    RoutingTargetKind,
    TaskValueClass,
)
from dual_ai_orchestrator.persistence import EventStore, init_db

_EXPECTED_KIND = {
    TaskValueClass.LOW_VALUE: RoutingTargetKind.LOW_COST_MODEL,
    TaskValueClass.HIGH_VALUE: RoutingTargetKind.STRONG_MODEL,
    TaskValueClass.HIGH_RISK_REVIEW: RoutingTargetKind.HETEROGENEOUS_VERIFIER_MODEL,
    TaskValueClass.RULE_AUTOMATABLE: RoutingTargetKind.RULE_SYSTEM,
}
_EXPECTED_MODEL = {
    TaskValueClass.LOW_VALUE: DEFAULT_ROUTING_POLICY.low_cost_model,
    TaskValueClass.HIGH_VALUE: DEFAULT_ROUTING_POLICY.strong_model,
    TaskValueClass.HIGH_RISK_REVIEW: DEFAULT_ROUTING_POLICY.verifier_model,
    TaskValueClass.RULE_AUTOMATABLE: None,
}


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
    value_class=st.sampled_from(list(TaskValueClass)),
    task_n=st.integers(min_value=0, max_value=9999),
)
def test_routing_is_deterministic_and_recorded(
    value_class: TaskValueClass, task_n: int, tmp_path_factory
) -> None:
    db_path = tmp_path_factory.mktemp("route") / "orchestrator.db"
    db = init_db(db_path)
    try:
        cs = CostSentinel(db, EventStore(db), project_id="p1", hard_budget=1_000.0)
        task_id = f"t{task_n}"

        target = cs.route(_make_task(task_id), value_class)

        # Deterministic mapping onto the correct target kind/model.
        assert target.kind is _EXPECTED_KIND[value_class]
        assert target.model == _EXPECTED_MODEL[value_class]

        if value_class is TaskValueClass.RULE_AUTOMATABLE:
            # R17.8: rule system handles it, no LLM call is initiated.
            assert target.uses_llm is False
            assert target.model is None
        else:
            assert target.uses_llm is True
            assert target.model is not None

        if value_class is TaskValueClass.HIGH_RISK_REVIEW:
            # R17.7: the reviewer is heterogeneous with the Executor.
            policy = DEFAULT_ROUTING_POLICY
            assert policy.family_of(target.model) != policy.family_of(
                target.executor_model
            )

        # Determinism: routing the same tier again yields an identical target.
        again = cs.route(_make_task(task_id + "-b"), value_class)
        assert (again.kind, again.model, again.uses_llm) == (
            target.kind,
            target.model,
            target.uses_llm,
        )

        # R17.9: the routing decision is recorded into the Cost_Ledger projection.
        in_ledger = db.execute(
            "SELECT COUNT(*) FROM cost_ledger WHERE event_id IN "
            "(SELECT event_id FROM events WHERE event_type = ? AND task_id = ?)",
            (EventType.MODEL_ROUTED.value, task_id),
        ).fetchone()[0]
        assert in_ledger == 1
    finally:
        db.close()
