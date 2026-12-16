"""Unit tests for ConstitutionManager change-request flow (spec task 11.4).

Covers Requirement 29 (links R2.9) against a real on-disk SQLite database, the
append-only EventStore and the versioned constitution tables:

* R29.3 deterministic grading of change types from target fields;
* R29.4 (core invariant) protected fields never auto-applied, never AI-approved,
  always escalated; original value preserved;
* R29.5 low-risk (wording_refinement / within-threshold execution_constraint)
  auto-approved by Supervisor;
* R29.6 high-risk / over-threshold escalated to Human, not applied;
* R29.7 every submission and approval/rejection appends a
  CONSTITUTION_CHANGE_REQUEST event binding the effective constitution version.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.common.models import (
    ActorRef,
    ClaimLevel,
    ClaimPolicy,
    ConstitutionChangeRequest,
    EventType,
    ResourceConstraint,
)
from dual_ai_orchestrator.control_plane import (
    ConstitutionManager,
    EscalationCategory,
    classify_change_type,
)
from dual_ai_orchestrator.persistence import (
    ConstitutionChangeRequestRepository,
    ConstitutionRepository,
    ConstitutionService,
    EventStore,
    init_db,
)

PROJECT = "proj-1"
SUPERVISOR = ActorRef(actor_type="supervisor", actor_id="sup-1")
HUMAN = ActorRef(actor_type="human", actor_id="researcher")
EXECUTOR = ActorRef(actor_type="executor", actor_id="exec-1")


@pytest.fixture
def conn(tmp_path) -> sqlite3.Connection:
    c = init_db(tmp_path / "orchestrator.db")
    try:
        yield c
    finally:
        c.close()


@pytest.fixture
def service(conn: sqlite3.Connection) -> ConstitutionService:
    svc = ConstitutionService(ConstitutionRepository(conn))
    svc.create_constitution(
        PROJECT,
        identity="researcher",
        central_question="Why does SAM2 lose memory?",
        primary_claim="memory bank overflow",
        publication_target="CVPR 2026",
        ethics_policy="no fabrication",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.INTERPRETATION),
        priority=["correctness"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )
    return svc


@pytest.fixture
def manager(conn: sqlite3.Connection, service: ConstitutionService) -> ConstitutionManager:
    return ConstitutionManager(
        EventStore(conn), ConstitutionChangeRequestRepository(conn), service
    )


def _ccr(ccr_id: str, target_fields, change_type, proposed_by=SUPERVISOR):
    return ConstitutionChangeRequest(
        ccr_id=ccr_id,
        project_id=PROJECT,
        target_fields=list(target_fields),
        change_type=change_type,
        proposed_by=proposed_by,
    )


# --- R29.3 deterministic grading ---------------------------------------------
@pytest.mark.parametrize(
    "fields,declared,expected",
    [
        (["primary_claim"], "wording_refinement", "primary_claim_change"),
        (["publication_target"], "wording_refinement", "publication_target_change"),
        (["central_question"], "execution_constraint", "academic_boundary_change"),
        (["ethics_policy"], "budget_change", "academic_boundary_change"),
        (["identity"], None, "wording_refinement"),
        (["priority"], "execution_constraint", "execution_constraint"),
        (["resource_constraints"], "budget_change", "budget_change"),
        (["resource_constraints"], None, "execution_constraint"),
    ],
)
def test_classify_change_type_deterministic(fields, declared, expected) -> None:
    assert classify_change_type(fields, declared) == expected


def test_protected_field_overrides_benign_declared_label(manager) -> None:
    # A protected change can never hide behind a benign declared label (R29.3/R29.4).
    outcome = manager.submit_change_request(
        _ccr("c1", ["primary_claim"], "wording_refinement")
    )
    assert outcome.change_type == "primary_claim_change"
    assert outcome.touches_protected is True


# --- R29.5 low-risk auto-approval --------------------------------------------
def test_wording_refinement_auto_approved(manager) -> None:
    outcome = manager.submit_change_request(_ccr("c1", ["identity"], "wording_refinement"))
    assert outcome.disposition == "auto_approved"
    assert outcome.applied is True
    assert outcome.approval == "auto_approved"
    assert outcome.escalation_category is None


def test_within_threshold_execution_constraint_auto_approved(manager) -> None:
    outcome = manager.submit_change_request(
        _ccr("c1", ["priority"], "execution_constraint"), within_threshold=True
    )
    assert outcome.disposition == "auto_approved"
    assert outcome.applied is True


def test_within_threshold_budget_change_auto_approved(manager) -> None:
    outcome = manager.submit_change_request(
        _ccr("c1", ["resource_constraints"], "budget_change"), within_threshold=True
    )
    assert outcome.disposition == "auto_approved"


# --- R29.6 high-risk / over-threshold escalation -----------------------------
def test_over_threshold_execution_constraint_escalates(manager) -> None:
    outcome = manager.submit_change_request(
        _ccr("c1", ["priority"], "execution_constraint"), within_threshold=False
    )
    assert outcome.disposition == "escalate_human"
    assert outcome.applied is False


def test_over_threshold_budget_change_escalates(manager) -> None:
    outcome = manager.submit_change_request(
        _ccr("c1", ["resource_constraints"], "budget_change"), within_threshold=False
    )
    assert outcome.disposition == "escalate_human"
    assert outcome.applied is False


# --- R29.4 core invariant: protected fields ----------------------------------
@pytest.mark.parametrize(
    "field", ["central_question", "primary_claim", "publication_target", "ethics_policy"]
)
def test_protected_field_change_always_escalates_never_applied(manager, field) -> None:
    outcome = manager.submit_change_request(
        _ccr("c1", [field], "wording_refinement"), within_threshold=True
    )
    assert outcome.touches_protected is True
    assert outcome.disposition == "escalate_human"  # R29.4 never auto-applied
    assert outcome.applied is False
    assert outcome.approval == "pending"
    assert outcome.escalation_category == EscalationCategory.CONSTITUTION_PROTECTED_CHANGE
    assert outcome.cause_signature == field  # de-dup boundary input


def test_ai_cannot_approve_protected_change(conn, manager) -> None:
    manager.submit_change_request(_ccr("c1", ["primary_claim"], "primary_claim_change"))
    # An AI role (supervisor/executor) attempting approval is denied (R29.4).
    for ai in (SUPERVISOR, EXECUTOR):
        result = manager.attempt_approval("c1", ai, approved=True)
        assert result.approved is False
        assert result.denied_reason is not None
        assert result.event is None
    # The CCR stays pending - field unchanged.
    assert ConstitutionChangeRequestRepository(conn).get("c1").approval == "pending"


def test_human_can_approve_protected_change(manager) -> None:
    manager.submit_change_request(_ccr("c1", ["primary_claim"], "primary_claim_change"))
    result = manager.attempt_approval("c1", HUMAN, approved=True)
    assert result.approved is True
    assert result.approval == "human_approved"
    assert result.event is not None


def test_human_can_reject_protected_change(manager) -> None:
    manager.submit_change_request(_ccr("c1", ["publication_target"], "publication_target_change"))
    result = manager.attempt_approval("c1", HUMAN, approved=False)
    assert result.approved is False
    assert result.approval == "rejected"
    assert result.event is not None


# --- R29.7 audit events ------------------------------------------------------
def test_submit_appends_constitution_change_request_event(conn, manager) -> None:
    outcome = manager.submit_change_request(_ccr("c1", ["identity"], "wording_refinement"))
    assert outcome.event.event_type == EventType.CONSTITUTION_CHANGE_REQUEST
    # bound to the effective constitution version (R29.2)
    assert outcome.event.constitution_version == 1
    events = EventStore(conn).query(
        event_type=EventType.CONSTITUTION_CHANGE_REQUEST, project_id=PROJECT
    )
    assert len(events) == 1
    assert events[0].payload_json["change_type"] == "wording_refinement"
    assert events[0].payload_json["result"] == "auto_approved"


def test_approval_appends_event_with_approver_and_result(conn, manager) -> None:
    manager.submit_change_request(_ccr("c1", ["ethics_policy"], "academic_boundary_change"))
    manager.attempt_approval("c1", HUMAN, approved=True)
    events = EventStore(conn).query(
        event_type=EventType.CONSTITUTION_CHANGE_REQUEST, project_id=PROJECT
    )
    # one for submission + one for human approval
    assert len(events) == 2
    approval_events = [e for e in events if e.payload_json["result"] == "human_approved"]
    assert len(approval_events) == 1
    assert approval_events[0].payload_json["approver"] == "human"


def test_attempt_approval_unknown_ccr_raises(manager) -> None:
    with pytest.raises(LookupError):
        manager.attempt_approval("nope", HUMAN)
