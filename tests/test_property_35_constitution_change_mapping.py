"""Property 35 - constitution change type deterministic mapping (spec task 11.6).

# Feature: dual-ai-research-orchestrator, Property 35

**Validates: Requirements 29.3, 29.5, 29.6, 29.7**

For a random change request the deterministic grading (R29.3) and disposition
(R29.5 auto-approve / R29.6 escalate) follow a fixed rule table:

* a change touching any Protected_Constitution_Field always escalates;
* otherwise the derived change type decides:
  - high-risk types (``primary_claim_change`` / ``publication_target_change`` /
    ``academic_boundary_change``) always escalate (R29.6);
  - threshold-gated types (``execution_constraint`` / ``budget_change``)
    auto-approve only when within threshold, otherwise escalate (R29.5 / R29.6);
  - ``wording_refinement`` always auto-approves (R29.5).

Every submission also appends a ``CONSTITUTION_CHANGE_REQUEST`` audit event
(R29.7), and the grading is deterministic (same input -> same type). This is a
pure deterministic control-plane component; no Provider / AI stub is needed.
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
    EventType,
    ResourceConstraint,
)
from dual_ai_orchestrator.control_plane import (
    ConstitutionManager,
    classify_change_type,
)
from dual_ai_orchestrator.persistence import (
    ConstitutionChangeRequestRepository,
    ConstitutionRepository,
    ConstitutionService,
    EventStore,
    init_db,
)

_PROJECT = "proj-1"
_SUPERVISOR = ActorRef(actor_type="supervisor", actor_id="sup-1")

_ALL_FIELDS = sorted(
    PROTECTED_CONSTITUTION_FIELDS
    | {"identity", "priority", "resource_constraints", "claim_policy"}
)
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

_ALWAYS_ESCALATE = {
    "primary_claim_change",
    "publication_target_change",
    "academic_boundary_change",
}
_THRESHOLD_GATED = {"execution_constraint", "budget_change"}


def _expected_disposition(target_fields, declared, within_threshold) -> str:
    """Independent reference implementation of the R29.4-R29.6 rule table."""
    if set(target_fields) & PROTECTED_CONSTITUTION_FIELDS:
        return "escalate_human"  # R29.4 / R29.6
    change_type = classify_change_type(target_fields, declared)
    if change_type in _ALWAYS_ESCALATE:
        return "escalate_human"  # R29.6
    if change_type in _THRESHOLD_GATED:
        return "auto_approved" if within_threshold else "escalate_human"  # R29.5/29.6
    return "auto_approved"  # wording_refinement (R29.5)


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


@settings(max_examples=100)
@given(
    target_fields=st.lists(
        st.sampled_from(_ALL_FIELDS), min_size=1, max_size=4, unique=True
    ),
    declared=_DECLARED_TYPES,
    within_threshold=st.booleans(),
)
def test_change_type_mapping_is_deterministic(
    target_fields, declared, within_threshold
) -> None:
    conn = init_db()
    try:
        manager = _manager(conn)

        # R29.3: grading is a pure deterministic function of the inputs.
        derived_1 = classify_change_type(target_fields, declared)
        derived_2 = classify_change_type(list(reversed(target_fields)), declared)
        assert derived_1 == derived_2

        outcome = manager.submit_change_request(
            ConstitutionChangeRequest(
                ccr_id=uuid.uuid4().hex,
                project_id=_PROJECT,
                target_fields=list(target_fields),
                change_type=declared,
                proposed_by=_SUPERVISOR,
            ),
            within_threshold=within_threshold,
        )

        assert outcome.change_type == derived_1
        # R29.5 / R29.6: disposition matches the independent rule table.
        expected = _expected_disposition(target_fields, declared, within_threshold)
        assert outcome.disposition == expected
        assert outcome.applied is (expected == "auto_approved")
        assert outcome.approval == (
            "auto_approved" if expected == "auto_approved" else "pending"
        )

        # R29.7: a CONSTITUTION_CHANGE_REQUEST audit event was appended, bound to
        # the effective constitution version (R29.2).
        assert outcome.event.event_type == EventType.CONSTITUTION_CHANGE_REQUEST
        assert outcome.event.constitution_version == 1
        events = EventStore(conn).query(
            event_type=EventType.CONSTITUTION_CHANGE_REQUEST, project_id=_PROJECT
        )
        assert len(events) == 1
    finally:
        conn.close()
