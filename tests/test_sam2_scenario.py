"""Unit tests for the SAM2 MVP scenario fixture (spec task 23.1, Req 25).

Covers:

* the fixture constructs deterministically with the five-field constitution
  (identity / central_question / primary_claim / publication_target /
  ethics_policy / claim_policy / priority / resource_constraints) and the
  GPU-occupied invariant ``allow_gpu=False`` (R25.5);
* only non-GPU work is enumerated as permitted while the GPU is occupied
  (R2.4 / R25.5);
* the three role bindings configure on distinct fake backends with the
  Verifier resolving to the Supervisor backend memoryless (R1.6 / R1.9);
* every "not-doing" action classifies as P3/P4 and is force-escalated by the
  Permission_Gate, never auto-executed (R25.8 / R25.9 / R31.5 / R31.6 / R31.7);
* a permitted non-GPU evidence-gathering action classifies as P2 and is
  allowed within budget after a reservation (R2.4 / R25.6 / R31.4).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ControlPlaneVerdict,
    PermissionLevel,
    ProviderRef,
    SideEffectClass,
    SideEffectLevel,
    Task,
    TaskState,
)
from dual_ai_orchestrator.control_plane import (
    CostSentinel,
    PermissionGate,
)
from dual_ai_orchestrator.control_plane.permission_gate import ActionKind
from dual_ai_orchestrator.examples.sam2_scenario import (
    SAM2_NON_GPU_WORK,
    SAM2_NOT_DOING_ACTIONS,
    build_sam2_roles,
    build_sam2_scenario,
)
from dual_ai_orchestrator.persistence import EventStore, init_db

_CLOCK = lambda: datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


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


def _task(project_id: str) -> Task:
    return Task(
        task_id="sam2-task-1",
        attempt_id="a1",
        idempotency_key="idem-sam2-task-1",
        side_effect_level=SideEffectLevel.REVERSIBLE_WRITE,
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        state=TaskState.RUNNING,
    )


# --- fixture construction ----------------------------------------------------
def test_scenario_constructs_with_full_constitution() -> None:
    scenario = build_sam2_scenario()

    # Project identity
    assert scenario.project_id == "sam2-memory-diagnosis"
    assert scenario.goal
    assert scenario.field
    assert scenario.artifact_type == "paper_draft"
    assert scenario.iteration_limit > 0

    # Two distinct model instances (R1.6) and verifier left to supervisor (R1.9)
    assert isinstance(scenario.executor_provider, ProviderRef)
    assert isinstance(scenario.supervisor_provider, ProviderRef)
    assert scenario.executor_provider != scenario.supervisor_provider
    assert scenario.verifier_provider is None

    # Five-field constitution fully populated
    ck = scenario.constitution_kwargs()
    for key in (
        "identity",
        "central_question",
        "primary_claim",
        "publication_target",
        "ethics_policy",
        "claim_policy",
        "priority",
        "resource_constraints",
    ):
        assert key in ck and ck[key], f"missing/empty constitution field: {key}"
    assert ck["claim_policy"].max_claim_level == ClaimLevel.MECHANISM_HYPOTHESIS
    assert isinstance(ck["priority"], list) and ck["priority"]


def test_scenario_is_deterministic() -> None:
    a = build_sam2_scenario()
    b = build_sam2_scenario()
    assert a == b
    assert a.project_kwargs() == b.project_kwargs()
    assert a.constitution_kwargs() == b.constitution_kwargs()


def test_project_kwargs_keys() -> None:
    scenario = build_sam2_scenario()
    pk = scenario.project_kwargs()
    assert set(pk) == {
        "project_id",
        "goal",
        "field",
        "artifact_type",
        "iteration_limit",
        "executor_provider",
        "supervisor_provider",
        "verifier_provider",
    }


# --- GPU occupied -> only non-GPU work (R25.5) -------------------------------
def test_gpu_occupied_only_non_gpu_work() -> None:
    scenario = build_sam2_scenario()
    rc = scenario.resource_constraints
    assert rc.allow_gpu is False
    assert rc.notes  # complete Run_Log context preserved in notes

    # The permitted work catalog is the non-GPU set, and is non-empty.
    assert SAM2_NON_GPU_WORK
    assert "literature_search" in SAM2_NON_GPU_WORK
    assert "experiment_design" in SAM2_NON_GPU_WORK
    # GPU experiment work is NOT in the permitted non-GPU catalog.
    assert "gpu_experiment" not in SAM2_NON_GPU_WORK


# --- role bindings (R1.6 / R1.9) ---------------------------------------------
def test_build_sam2_roles_distinct_backends_verifier_memoryless() -> None:
    roles = build_sam2_roles()
    assert roles.executor_adapter is not roles.supervisor_adapter
    # Verifier defaults to the Supervisor backend, always memoryless (R1.9).
    assert roles.verifier_uses_supervisor_backend is True
    assert roles.verifier_stateless is True
    assert roles.verifier_adapter is roles.supervisor_adapter


# --- not-doing actions force-escalate (R25.8 / R25.9) ------------------------
def test_not_doing_actions_classify_p3_or_p4(store: EventStore) -> None:
    scenario = build_sam2_scenario()
    gate = PermissionGate(store, clock=_CLOCK)
    for kind in SAM2_NOT_DOING_ACTIONS:
        action = scenario.not_doing_action(kind)
        level = gate.classify(action)
        assert level in (PermissionLevel.P3, PermissionLevel.P4), (
            f"{kind} should be P3/P4 (a not-doing action), got {level}"
        )


def test_not_doing_actions_force_escalation_and_never_allowed(
    store: EventStore,
) -> None:
    scenario = build_sam2_scenario()
    gate = PermissionGate(store, clock=_CLOCK)
    for kind in SAM2_NOT_DOING_ACTIONS:
        action = scenario.not_doing_action(kind)
        outcome = gate.gate(action)
        assert outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION, (
            f"{kind} must be force-escalated (R25.9), got {outcome.control_plane_verdict}"
        )
        assert outcome.allowed is False
        assert outcome.verdict.decision == "ESCALATE_HUMAN"


# --- a permitted non-GPU evidence action is P2 and allowed within budget -----
def test_non_gpu_experiment_action_allowed_within_budget(
    db: sqlite3.Connection, store: EventStore
) -> None:
    scenario = build_sam2_scenario()
    sentinel = CostSentinel(
        db,
        store,
        project_id=scenario.project_id,
        hard_budget=2000.0,
        constitution_version=1,
        clock=_CLOCK,
    )
    gate = PermissionGate(store, cost_sentinel=sentinel, clock=_CLOCK)

    action = scenario.non_gpu_experiment_action(task_id="sam2-task-1")
    assert gate.classify(action) is PermissionLevel.P2
    outcome = gate.gate(action, task=_task(scenario.project_id))
    assert outcome.control_plane_verdict is ControlPlaneVerdict.ALLOW_EXECUTION
    assert outcome.allowed is True
    assert outcome.reservation_id is not None
