"""Unit tests for value-aware routing (spec task 6.5).

Covers, against a real on-disk SQLite database, R17.5-17.9:

* low-value tasks -> lower-cost model (R17.5);
* high-value tasks -> stronger model (R17.6);
* high-risk independent review -> a model heterogeneous with the Executor
  (R17.7), guaranteed by RoutingPolicy construction-time validation;
* rule-automatable simple tool calls -> rule system with NO LLM call (R17.8);
* every routing disposition is recorded to the unified event stream and projects
  into the Cost_Ledger (R17.9);
* routing is deterministic: the same value tier always yields the same target.
"""

from __future__ import annotations

import json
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
    CostSentinel,
    DEFAULT_ROUTING_POLICY,
    RoutingPolicy,
    RoutingTargetKind,
    TaskValueClass,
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
    routing_policy: RoutingPolicy | None = None,
    now: datetime = _FIXED_NOW,
) -> CostSentinel:
    return CostSentinel(
        db,
        store,
        project_id="p1",
        hard_budget=1_000.0,
        routing_policy=routing_policy,
        constitution_version=1,
        clock=lambda: now,
    )


def _routed_events(db: sqlite3.Connection) -> list[dict]:
    rows = db.execute(
        "SELECT payload_json FROM events WHERE event_type = ? ORDER BY created_at",
        (EventType.MODEL_ROUTED.value,),
    ).fetchall()
    return [json.loads(r[0]) for r in rows]


# --- R17.5 low-value -> lower-cost model ------------------------------------
def test_low_value_routes_to_low_cost_model(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store)
    target = cs.route(_make_task(), TaskValueClass.LOW_VALUE)
    assert target.kind is RoutingTargetKind.LOW_COST_MODEL
    assert target.model == DEFAULT_ROUTING_POLICY.low_cost_model
    assert target.uses_llm is True


# --- R17.6 high-value -> stronger model -------------------------------------
def test_high_value_routes_to_strong_model(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store)
    target = cs.route(_make_task(), TaskValueClass.HIGH_VALUE)
    assert target.kind is RoutingTargetKind.STRONG_MODEL
    assert target.model == DEFAULT_ROUTING_POLICY.strong_model
    assert target.uses_llm is True


# --- R17.7 high-risk review -> heterogeneous model --------------------------
def test_high_risk_review_routes_to_heterogeneous_model(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store)
    target = cs.route(_make_task(), TaskValueClass.HIGH_RISK_REVIEW)
    assert target.kind is RoutingTargetKind.HETEROGENEOUS_VERIFIER_MODEL
    assert target.model == DEFAULT_ROUTING_POLICY.verifier_model
    assert target.uses_llm is True
    # The reviewer's family differs from the Executor's family (R17.7).
    policy = DEFAULT_ROUTING_POLICY
    assert policy.family_of(target.model) != policy.family_of(target.executor_model)


# --- R17.8 rule-automatable -> rule system, no LLM --------------------------
def test_rule_automatable_routes_to_rule_system_without_llm(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store)
    target = cs.route(_make_task(), TaskValueClass.RULE_AUTOMATABLE)
    assert target.kind is RoutingTargetKind.RULE_SYSTEM
    assert target.model is None
    assert target.uses_llm is False


# --- R17.9 routing recorded to Cost_Ledger ----------------------------------
def test_routing_recorded_to_cost_ledger(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store)
    cs.route(_make_task("t-low"), TaskValueClass.LOW_VALUE)
    cs.route(_make_task("t-rule"), TaskValueClass.RULE_AUTOMATABLE)

    events = _routed_events(db)
    assert len(events) == 2
    value_classes = {e["value_class"] for e in events}
    assert value_classes == {"low_value", "rule_automatable"}
    rule_event = next(e for e in events if e["value_class"] == "rule_automatable")
    assert rule_event["uses_llm"] is False
    assert rule_event["model"] is None

    # Both routing events are visible through the Cost_Ledger projection (R17.9).
    in_ledger = db.execute(
        "SELECT COUNT(*) FROM cost_ledger WHERE event_id IN "
        "(SELECT event_id FROM events WHERE event_type = ?)",
        (EventType.MODEL_ROUTED.value,),
    ).fetchone()[0]
    assert in_ledger == 2


def test_routing_event_traces_to_task(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store)
    cs.route(_make_task("t-42"), TaskValueClass.HIGH_VALUE)
    row = db.execute(
        "SELECT task_id FROM events WHERE event_type = ?",
        (EventType.MODEL_ROUTED.value,),
    ).fetchone()
    assert row[0] == "t-42"


# --- determinism (Property 22 spirit) ---------------------------------------
def test_routing_is_deterministic(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store)
    first = cs.route(_make_task("a"), TaskValueClass.HIGH_VALUE)
    second = cs.route(_make_task("b"), TaskValueClass.HIGH_VALUE)
    assert (first.kind, first.model, first.uses_llm) == (
        second.kind,
        second.model,
        second.uses_llm,
    )


def test_every_value_class_maps_to_distinct_kind(
    db: sqlite3.Connection, store: EventStore
) -> None:
    cs = _sentinel(db, store)
    kinds = {
        vc: cs.route(_make_task(f"t-{vc.value}"), vc).kind for vc in TaskValueClass
    }
    assert kinds == {
        TaskValueClass.LOW_VALUE: RoutingTargetKind.LOW_COST_MODEL,
        TaskValueClass.HIGH_VALUE: RoutingTargetKind.STRONG_MODEL,
        TaskValueClass.HIGH_RISK_REVIEW: RoutingTargetKind.HETEROGENEOUS_VERIFIER_MODEL,
        TaskValueClass.RULE_AUTOMATABLE: RoutingTargetKind.RULE_SYSTEM,
    }


# --- RoutingPolicy validation -----------------------------------------------
def test_policy_rejects_homogeneous_verifier() -> None:
    # verifier_model shares the Executor's family -> R17.7 cannot be honoured.
    with pytest.raises(ValueError):
        RoutingPolicy(
            low_cost_model="m-low",
            strong_model="m-strong",
            verifier_model="m-verifier",
            executor_model="m-strong",
            model_families={
                "m-low": "openai",
                "m-strong": "openai",
                "m-verifier": "openai",
            },
        )


def test_policy_rejects_unknown_family() -> None:
    with pytest.raises(ValueError):
        RoutingPolicy(
            low_cost_model="m-low",
            strong_model="m-strong",
            verifier_model="m-verifier",
            executor_model="m-strong",
            model_families={"m-low": "openai", "m-strong": "openai"},  # verifier missing
        )


def test_custom_policy_routes_to_configured_models(
    db: sqlite3.Connection, store: EventStore
) -> None:
    policy = RoutingPolicy(
        low_cost_model="haiku",
        strong_model="opus",
        verifier_model="gpt-4o",
        executor_model="opus",
        model_families={"haiku": "anthropic", "opus": "anthropic", "gpt-4o": "openai"},
    )
    cs = _sentinel(db, store, routing_policy=policy)
    assert cs.route(_make_task("a"), TaskValueClass.LOW_VALUE).model == "haiku"
    assert cs.route(_make_task("b"), TaskValueClass.HIGH_VALUE).model == "opus"
    assert cs.route(_make_task("c"), TaskValueClass.HIGH_RISK_REVIEW).model == "gpt-4o"
