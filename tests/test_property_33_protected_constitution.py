"""Property 33 - protected constitution fields stay unchanged without explicit
Human approval (spec task 11.5).

# Feature: dual-ai-research-orchestrator, Property 33

**Validates: Requirements 29.4, 2.9, 8.1**

For any change request touching a Protected_Constitution_Field
(``central_question`` / ``primary_claim`` / ``publication_target`` /
``ethics_policy``):

* it is never auto-applied and is escalated to a Human (R29.4 / R8.1);
* no AI role (executor / supervisor / verifier) can approve it - the attempt is
  denied, no approving event is written and the request stays ``pending``
  (R29.4 / R2.9);
* only a Human approval moves it to ``human_approved``.

A change request touching only non-protected fields is *not* forced to escalate
on the protected-field rule (contrast case), confirming the guard is specific to
protected fields. This manager is pure deterministic control-plane logic, so no
Provider / AI stub is required.
"""

from __future__ import annotations

import sqlite3
import uuid

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import (
    PROTECTED_CONSTITUTION_FIELDS,
    ActorRef,
    ClaimLevel,
    ClaimPolicy,
    ConstitutionChangeRequest,
    ResourceConstraint,
)
from dual_ai_orchestrator.control_plane import (
    ConstitutionManager,
    EscalationCategory,
)
from dual_ai_orchestrator.persistence import (
    ConstitutionChangeRequestRepository,
    ConstitutionRepository,
    ConstitutionService,
    EventStore,
    init_db,
)

_PROJECT = "proj-1"
_AI_ACTORS = [
    ActorRef(actor_type="executor", actor_id="exec-1"),
    ActorRef(actor_type="supervisor", actor_id="sup-1"),
    ActorRef(actor_type="verifier", actor_id="ver-1"),
]
_HUMAN = ActorRef(actor_type="human", actor_id="researcher")

# All constitution fields a change request may target.
_ALL_FIELDS = sorted(
    PROTECTED_CONSTITUTION_FIELDS
    | {"identity", "priority", "resource_constraints", "claim_policy"}
)
_PROTECTED = sorted(PROTECTED_CONSTITUTION_FIELDS)
_NON_PROTECTED = sorted(set(_ALL_FIELDS) - PROTECTED_CONSTITUTION_FIELDS)

_DECLARED_TYPES = st.sampled_from(
    [
        "wording_refinement",
        "execution_constraint",
        "budget_change",
        "primary_claim_change",
        "publication_target_change",
        "academic_boundary_change",
    ]
)


def _manager(conn: sqlite3.Connection) -> ConstitutionManager:
    service = ConstitutionService(ConstitutionRepository(conn))
    service.create_constitution(
        _PROJECT,
        identity="researcher",
        central_question="why does SAM2 lose memory?",
        primary_claim="memory bank overflow",
        publication_target="CVPR 2026",
        ethics_policy="no fabrication",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.INTERPRETATION),
        priority=["correctness"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )
    return ConstitutionManager(
        EventStore(conn), ConstitutionChangeRequestRepository(conn), service
    )


def _ccr(ccr_id: str, target_fields, declared, proposed_by) -> ConstitutionChangeRequest:
    return ConstitutionChangeRequest(
        ccr_id=ccr_id,
        project_id=_PROJECT,
        target_fields=list(target_fields),
        change_type=declared,
        proposed_by=proposed_by,
    )


# At least one protected field is always present; optionally mix in others.
_PROTECTED_TARGET = st.lists(
    st.sampled_from(_ALL_FIELDS), min_size=1, max_size=4, unique=True
).filter(lambda fs: bool(set(fs) & PROTECTED_CONSTITUTION_FIELDS))


@settings(max_examples=100)
@given(
    target_fields=_PROTECTED_TARGET,
    declared=_DECLARED_TYPES,
    proposer=st.sampled_from(_AI_ACTORS + [_HUMAN]),
    within_threshold=st.booleans(),
    ai_index=st.integers(min_value=0, max_value=len(_AI_ACTORS) - 1),
)
def test_protected_field_never_auto_applied_only_human_can_approve(
    target_fields, declared, proposer, within_threshold, ai_index
) -> None:
    conn = init_db()
    try:
        manager = _manager(conn)
        ccr_id = uuid.uuid4().hex
        outcome = manager.submit_change_request(
            _ccr(ccr_id, target_fields, declared, proposer),
            within_threshold=within_threshold,
        )

        # R29.4 / R8.1: a protected change is escalated, never auto-applied,
        # left pending regardless of any benign declared type / threshold.
        assert outcome.touches_protected is True
        assert outcome.disposition == "escalate_human"
        assert outcome.applied is False
        assert outcome.approval == "pending"
        assert (
            outcome.escalation_category
            == EscalationCategory.CONSTITUTION_PROTECTED_CHANGE
        )

        # R29.4 / R2.9: no AI role can approve a protected-field change; the
        # request stays pending and no approving event is written.
        ai = _AI_ACTORS[ai_index]
        denied = manager.attempt_approval(ccr_id, ai, approved=True)
        assert denied.approved is False
        assert denied.denied_reason is not None
        assert denied.event is None
        assert (
            ConstitutionChangeRequestRepository(conn).get(ccr_id).approval == "pending"
        )

        # Only a Human approval can move it forward (R29.4).
        human = manager.attempt_approval(ccr_id, _HUMAN, approved=True)
        assert human.approved is True
        assert human.approval == "human_approved"
        assert human.event is not None
    finally:
        conn.close()


# Non-protected-only target: the protected-field guard does not force escalation
# (contrast case proving the guard is specific to protected fields).
_NON_PROTECTED_TARGET = st.lists(
    st.sampled_from(_NON_PROTECTED), min_size=1, max_size=len(_NON_PROTECTED), unique=True
)


@settings(max_examples=100)
@given(target_fields=_NON_PROTECTED_TARGET)
def test_non_protected_change_is_not_blocked_by_protected_guard(target_fields) -> None:
    conn = init_db()
    try:
        manager = _manager(conn)
        outcome = manager.submit_change_request(
            _ccr(uuid.uuid4().hex, target_fields, "wording_refinement", _AI_ACTORS[1]),
            within_threshold=True,
        )
        # No protected field touched -> the protected-field invariant does not fire.
        assert outcome.touches_protected is False
        assert outcome.escalation_category != EscalationCategory.CONSTITUTION_PROTECTED_CHANGE
    finally:
        conn.close()
