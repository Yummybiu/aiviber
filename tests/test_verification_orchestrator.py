"""Unit tests for the stage-independent Verifier review orchestration.

Spec task 17.1 (Req 5.5 / 9.1 / 9.4). Covers:

* R5.5 / R9.1 - a stage must complete review before the next stage may begin
  (the gate); review input is built through the Evidence Firewall;
* R9.4 - problems route to a correction directive or escalate via the
  Escalation_Gateway, and the review outcome is recorded to the Decision_Ledger.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from dual_ai_orchestrator.cognitive_plane import (
    ClaimRisk,
    ClaimUnderReview,
    EvidenceFirewall,
    StageNotVerifiedError,
    VerificationOrchestrator,
    VerifierRole,
)
from dual_ai_orchestrator.common.models import (
    CheckpointRef,
    ClaimLevel,
    ClaimPolicy,
    EventType,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    TaskState,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationCategory,
    EscalationContext,
    EscalationGateway,
)
from dual_ai_orchestrator.persistence import (
    EventStore,
    LedgerProjection,
    LedgerType,
    init_db,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter

SUPERVISOR_PROVIDER = ProviderRef(provider="openai", model="gpt-4o")


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


def _constitution() -> ProjectConstitution:
    return ProjectConstitution(
        version=2,
        identity="vision researcher",
        central_question="why does long-video memory fail?",
        primary_claim="memory decays with frame distance",
        publication_target="CVPR",
        ethics_policy="no fabrication",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.PROVEN_CONCLUSION),
        priority=["experiments"],
        resource_constraints=ResourceConstraint(),
    )


def _evidence() -> dict:
    return {
        "raw_evidence_references": ["ev://1"],
        "experiment_configs": ["cfg"],
        "result_hashes": ["h1"],
        "statistical_summaries": {"p": 0.01},
        "relevant_citations": ["doi:1"],
        "known_limitations": ["small n"],
        "requested_verdict_schema": {"type": "object"},
    }


def _verdict_payload(verdict: str, level: str = "interpretation") -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "simpler_explanations": "could be a logging artifact",
            "falsification_condition": "stable memory across 10k frames",
            "proven_claim_level": level,
        }
    )


def _orchestrator(
    db: sqlite3.Connection,
    verdict: str,
    *,
    gateway: EscalationGateway | None = None,
) -> VerificationOrchestrator:
    firewall = EvidenceFirewall(SUPERVISOR_PROVIDER)
    verifier = VerifierRole(FakeProviderAdapter(scripted_responses=[_verdict_payload(verdict)]))
    return VerificationOrchestrator(
        evidence_firewall=firewall,
        verifier_role=verifier,
        event_store=EventStore(db),
        project_id="p1",
        constitution_version=2,
        escalation_gateway=gateway,
    )


def _claim(risk: ClaimRisk = ClaimRisk.LOW) -> ClaimUnderReview:
    return ClaimUnderReview(
        claim_under_review="memory decays with frame distance",
        claim_level=ClaimLevel.INTERPRETATION,
        risk=risk,
    )


# ---------------------------------------------------------------------------
# R9.1 review runs through the firewall + R5.5/R9.1 gate
# ---------------------------------------------------------------------------


def test_supported_review_proceeds_and_records_decision(db: sqlite3.Connection) -> None:
    orch = _orchestrator(db, "supported")
    outcome = orch.verify_stage(
        stage_id="stage-1",
        claim=_claim(),
        evidence=_evidence(),
        constitution=_constitution(),
    )
    assert outcome.passed is True
    assert outcome.disposition == "PROCEED"
    assert outcome.correction_directive is None
    # whitelisted package built via the firewall
    assert outcome.package.claim_under_review == "memory decays with frame distance"

    # Decision_Ledger records the review (R9.4).
    entries = LedgerProjection(db).project(LedgerType.DECISION)
    assert {e.event_type for e in entries} == {EventType.DECISION_APPROVED}


def test_gate_blocks_next_stage_until_reviewed(db: sqlite3.Connection) -> None:
    orch = _orchestrator(db, "supported")
    assert orch.is_stage_verified("stage-1") is False
    with pytest.raises(StageNotVerifiedError):
        orch.ensure_verified("stage-1")

    orch.verify_stage(
        stage_id="stage-1",
        claim=_claim(),
        evidence=_evidence(),
        constitution=_constitution(),
    )
    assert orch.is_stage_verified("stage-1") is True
    # now advancing past stage-1 is allowed (no raise)
    orch.ensure_verified("stage-1")


# ---------------------------------------------------------------------------
# R9.4 problem -> correction directive
# ---------------------------------------------------------------------------


def test_weak_verdict_routes_to_correction(db: sqlite3.Connection) -> None:
    orch = _orchestrator(db, "unsupported")
    outcome = orch.verify_stage(
        stage_id="stage-1",
        claim=_claim(),
        evidence=_evidence(),
        constitution=_constitution(),
    )
    assert outcome.passed is False
    assert outcome.disposition == "CORRECTION"
    assert outcome.correction_directive is not None
    assert "stage-1" in outcome.correction_directive

    entries = LedgerProjection(db).project(LedgerType.DECISION)
    assert {e.event_type for e in entries} == {EventType.EVIDENCE_REQUIRED}


# ---------------------------------------------------------------------------
# R9.4 problem -> escalation (contradicted, or high risk)
# ---------------------------------------------------------------------------


def test_contradicted_verdict_escalates(db: sqlite3.Connection) -> None:
    orch = _orchestrator(db, "contradicted")
    outcome = orch.verify_stage(
        stage_id="stage-1",
        claim=_claim(),
        evidence=_evidence(),
        constitution=_constitution(),
    )
    assert outcome.disposition == "ESCALATION"
    entries = LedgerProjection(db).project(LedgerType.DECISION)
    assert {e.event_type for e in entries} == {EventType.HUMAN_ESCALATED}


def test_high_risk_problem_escalates(db: sqlite3.Connection) -> None:
    orch = _orchestrator(db, "weakly_supported")
    outcome = orch.verify_stage(
        stage_id="stage-1",
        claim=_claim(risk=ClaimRisk.HIGH),
        evidence=_evidence(),
        constitution=_constitution(),
    )
    assert outcome.disposition == "ESCALATION"


def test_escalation_routes_through_gateway(db: sqlite3.Connection) -> None:
    gateway = EscalationGateway(EventStore(db))
    orch = _orchestrator(db, "contradicted", gateway=gateway)
    ctx = EscalationContext(
        project_id="p1",
        task_id="t1",
        failure_category="claim_integrity",
        what_happened="verifier contradicted the claim",
        what_completed="stage-1 draft",
        irreversible_occurred=False,
        system_status="paused",
        suggested_human_action="review the claim",
        safe_resume_point=CheckpointRef(checkpoint_id="cp1", session_id="s1", cycle_seq=1),
        escalation_category=EscalationCategory.CLAIM_INTEGRITY,
        cause_signature="contradicted:claim-3",
        current_task_state=TaskState.RUNNING,
    )
    outcome = orch.verify_stage(
        stage_id="stage-1",
        claim=_claim(),
        evidence=_evidence(),
        constitution=_constitution(),
        task_id="t1",
        escalation_context=ctx,
    )
    assert outcome.escalation is not None
    assert outcome.escalation.is_new is True

    # An Incident was created in the Incident_Ledger (R9.4 escalation path).
    incidents = LedgerProjection(db).project(LedgerType.INCIDENT)
    assert any(e.event_type == EventType.INCIDENT_CREATED for e in incidents)


# ---------------------------------------------------------------------------
# R9.5 hook: claim admission reported
# ---------------------------------------------------------------------------


def test_proven_claim_blocked_when_not_supported(db: sqlite3.Connection) -> None:
    orch = _orchestrator(db, "insufficient_evidence")
    claim = ClaimUnderReview(
        claim_under_review="memory provably decays",
        claim_level=ClaimLevel.PROVEN_CONCLUSION,
        risk=ClaimRisk.LOW,
    )
    outcome = orch.verify_stage(
        stage_id="stage-1",
        claim=claim,
        evidence=_evidence(),
        constitution=_constitution(),
    )
    assert outcome.claim_admission.admitted is False
    assert outcome.claim_admission.blocked_as_proven is True
