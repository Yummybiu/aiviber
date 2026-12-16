"""Unit tests for core domain data types (spec task 1.2).

These confirm the pure data contracts:

* models can be instantiated with valid data;
* field constraints (min/max length, ge/le bounds, Literal enums) reject
  out-of-range / missing input;
* immutable models (``frozen=True``) cannot be mutated;
* ``VerifierPackage`` (``extra="forbid"``) rejects unknown fields, blocking
  narrative leakage.

No behavioral logic is exercised - this is a structural-contract task.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from dual_ai_orchestrator.common import (
    PROTECTED_CONSTITUTION_FIELDS,
    ActorRef,
    Budget,
    BudgetReservation,
    CheckpointRef,
    ClaimLevel,
    ClaimPolicy,
    ConstitutionChangeRequest,
    DecisionRequest,
    Event,
    EventType,
    IncidentPackage,
    Lease,
    Option,
    PermissionLevel,
    PermissionVerdict,
    Project,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    SideEffectClass,
    SideEffectLevel,
    SupervisorDecision,
    Task,
    TaskState,
    Triage,
    VerifierPackage,
)

NOW = datetime(2025, 1, 1, 12, 0, 0, 123_000, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Construction (happy path)
# ---------------------------------------------------------------------------


def _valid_project(**overrides) -> Project:
    data = dict(
        project_id="p1",
        goal="diagnose SAM2 long-video memory failure",
        field="computer vision",
        artifact_type="paper",
        executor_provider=ProviderRef(provider="openai", model="gpt-4o"),
        supervisor_provider=ProviderRef(provider="anthropic", model="claude-3"),
    )
    data.update(overrides)
    return Project(**data)


def test_project_defaults_and_construction() -> None:
    p = _valid_project()
    assert p.iteration_limit == 20  # R1.4 default
    assert p.verifier_provider is None  # R1.9


def test_constitution_construction_and_protected_set() -> None:
    c = ProjectConstitution(
        version=1,
        identity="rigorous researcher",
        central_question="why does memory fail?",
        primary_claim="attention drift causes failure",
        publication_target="CVPR",
        ethics_policy="no fabrication",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.PROVEN_CONCLUSION),
        priority=["correctness", "novelty"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )
    assert c.version == 1
    assert PROTECTED_CONSTITUTION_FIELDS == {
        "central_question",
        "primary_claim",
        "publication_target",
        "ethics_policy",
    }


def test_task_and_enums_construction() -> None:
    t = Task(
        task_id="t1",
        attempt_id="a1",
        idempotency_key="experiment:abc",
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
        side_effect_class=SideEffectClass.NON_IDEMPOTENT_EXTERNAL,
        state=TaskState.PAUSED_AMBIGUOUS_OUTCOME,
    )
    assert t.result_hash is None
    assert t.checkpoint_before_execution is None
    assert TaskState.PAUSED_AMBIGUOUS_OUTCOME.value == "PAUSED_AMBIGUOUS_OUTCOME"


def test_event_and_incident_construction() -> None:
    ckpt = CheckpointRef(checkpoint_id="ck1", session_id="s1", cycle_seq=3)
    ev = Event(
        event_id="e1",
        project_id="p1",
        task_id=None,
        event_type=EventType.CORRECTION_APPENDED,
        payload_json={"k": "v"},
        created_at=NOW,
        actor_type="control_plane",
        actor_id="gov",
        constitution_version=1,
        correlation_id="corr1",
        causation_id=None,
    )
    assert ev.event_type is EventType.CORRECTION_APPENDED
    inc = IncidentPackage(
        incident_id="i1",
        project="p1",
        current_task="t1",
        failure_category="budget",
        what_happened="hard stop",
        what_completed="cycle 3",
        irreversible_occurred=False,
        system_status="paused",
        suggested_human_action="review",
        safe_resume_point=ckpt,
        options=["RESUME", "PAUSE"],
    )
    assert inc.provider_side_uncertainty is False  # default


def test_budget_and_reservation_and_lease() -> None:
    Budget(monthly_limit=100.0, project_limit=50.0, daily_limit=10.0, hard_budget=120.0)
    r = BudgetReservation(
        reservation_id="r1",
        project_id="p1",
        task_id="t1",
        provider="openai",
        model="gpt-4o",
        estimated_upper_bound=1.5,
    )
    assert r.status == "reserved"
    assert r.actual_cost is None
    Lease(
        lease_id="l1",
        task_id="t1",
        worker_id="w1",
        lease_expire_at=NOW,
        fencing_token=0,
    )


def test_permission_verdict_construction() -> None:
    v = PermissionVerdict(level=PermissionLevel.P2, decision="ALLOW_WITH_RESERVATION", reason="cost")
    assert v.level is PermissionLevel.P2


# ---------------------------------------------------------------------------
# Constraint enforcement (out-of-range / missing rejected)
# ---------------------------------------------------------------------------


def test_goal_length_bounds_rejected() -> None:
    with pytest.raises(ValidationError):
        _valid_project(goal="")  # below min_length=1
    with pytest.raises(ValidationError):
        _valid_project(goal="x" * 2001)  # above max_length=2000


def test_field_length_bounds_rejected() -> None:
    with pytest.raises(ValidationError):
        _valid_project(field="x" * 501)  # above max_length=500


def test_iteration_limit_bounds_rejected() -> None:
    with pytest.raises(ValidationError):
        _valid_project(iteration_limit=0)  # below ge=1
    with pytest.raises(ValidationError):
        _valid_project(iteration_limit=101)  # above le=100


def test_missing_required_field_rejected() -> None:
    with pytest.raises(ValidationError):
        Project(  # type: ignore[call-arg]
            project_id="p1",
            goal="g",
            field="f",
            artifact_type="paper",
            executor_provider=ProviderRef(provider="o", model="m"),
            # supervisor_provider missing
        )


def test_confidence_bounds_rejected() -> None:
    base = dict(
        decision="go",
        why="because",
        missing_evidence="none",
        required_validation="none",
        allowed_actions=[],
        forbidden_shortcuts=[],
        escalate_to_human=False,
        triage=Triage.AUTO_DECIDE,
    )
    SupervisorDecision(confidence=0.0, **base)
    SupervisorDecision(confidence=1.0, **base)
    with pytest.raises(ValidationError):
        SupervisorDecision(confidence=-0.01, **base)
    with pytest.raises(ValidationError):
        SupervisorDecision(confidence=1.01, **base)


def test_literal_enum_rejected() -> None:
    with pytest.raises(ValidationError):
        ConstitutionChangeRequest(
            ccr_id="c1",
            project_id="p1",
            target_fields=["primary_claim"],
            change_type="not_a_real_type",  # type: ignore[arg-type]
            proposed_by=ActorRef(actor_type="supervisor", actor_id="sup"),
        )


def test_reservation_status_literal_rejected() -> None:
    with pytest.raises(ValidationError):
        BudgetReservation(
            reservation_id="r1",
            project_id="p1",
            task_id="t1",
            provider="openai",
            model="gpt-4o",
            estimated_upper_bound=1.0,
            status="bogus",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Immutability (frozen) and extra="forbid"
# ---------------------------------------------------------------------------


def test_event_is_frozen() -> None:
    ev = Event(
        event_id="e1",
        project_id="p1",
        task_id="t1",
        event_type=EventType.CHECKPOINT_CREATED,
        payload_json={},
        created_at=NOW,
        actor_type="control_plane",
        actor_id="gov",
        constitution_version=1,
        correlation_id="corr1",
        causation_id="prev",
    )
    with pytest.raises(ValidationError):
        ev.event_id = "e2"  # type: ignore[misc]


def _valid_verifier_package(**overrides) -> VerifierPackage:
    data = dict(
        constitution_version=1,
        claim_under_review="attention drift causes failure",
        claim_level=ClaimLevel.MECHANISM_HYPOTHESIS,
        raw_evidence_references=["ref1"],
        experiment_configs=["cfg1"],
        result_hashes=["h1"],
        statistical_summaries={"p_value": 0.03},
        relevant_citations=["cite1"],
        known_limitations=["small n"],
        requested_verdict_schema={"verdict": "str"},
    )
    data.update(overrides)
    return VerifierPackage(**data)


def test_verifier_package_is_frozen() -> None:
    pkg = _valid_verifier_package()
    with pytest.raises(ValidationError):
        pkg.claim_under_review = "tampered"  # type: ignore[misc]


def test_verifier_package_forbids_extra_fields() -> None:
    # A narrative field must be rejected at the type layer (R30.2).
    with pytest.raises(ValidationError):
        _valid_verifier_package(executor_narrative="I really believe option B")


def test_decision_request_construction() -> None:
    dr = DecisionRequest(
        current_objective="pick model",
        completed="baseline done",
        decision_to_make="A or B",
        options=[Option(option_id="A", description="use big model")],
        evidence_per_option={"A": "faster"},
        cost_and_duration="2h",
        reversibility="reversible",
        main_uncertainty="cost",
        recommended_choice="A",
        if_postponed="blocked",
    )
    assert dr.options[0].option_id == "A"
