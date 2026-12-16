"""Stage-independent Verifier review orchestration (spec task 17.1, Req 5.5/9.1/9.4).

This deterministic cognitive-plane component sequences the *independent review*
that must happen at every stage boundary. It performs no AI semantic judgement
itself (that is the Verifier's job, invoked through :class:`VerifierRole`); it
performs no Provider SDK import. Its job is the orchestration contract:

* **R5.5 / R9.1 - review before advancing.** When the Executor completes a stage,
  the Orchestrator must trigger and *complete* an independent Verifier review of
  that stage's output **before** entering the next stage. :meth:`verify_stage`
  runs the review (its input built strictly through the
  :class:`EvidenceFirewall`, so the Verifier only ever sees a whitelisted
  :class:`VerifierPackage`); :meth:`is_stage_verified` /
  :meth:`ensure_verified` enforce the gate so a later stage cannot start until
  the current one has been reviewed.

* **R9.4 - route problems + record.** When the Verifier finds a problem the
  Orchestrator must either turn it into a correction directive for the Executor
  or escalate it to a Human via the :class:`EscalationGateway`; in every case it
  records the review outcome to the Decision_Ledger. :meth:`verify_stage`
  classifies the disposition deterministically, appends the corresponding
  Decision_Ledger event (``DECISION_APPROVED`` / ``EVIDENCE_REQUIRED`` /
  ``HUMAN_ESCALATED``) and, for escalations, routes through the deduplicating
  Escalation_Gateway when one is configured.

* **R9.5 hook.** Each reviewed claim is also passed through the
  :class:`ClaimGuard` so the outcome reports whether the claim may enter a
  subsequent Artifact as a proven conclusion (the guardrail itself is task 17.3).

The class holds only the set of stages that have completed review; the durable
record of every review lives in the append-only event stream (Decision_Ledger).
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from dual_ai_orchestrator.cognitive_plane.claim_guard import ClaimAdmission, ClaimGuard
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import (
    ClaimRisk,
    ClaimUnderReview,
    EvidenceFirewall,
)
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import (
    Event,
    EventType,
    ProjectConstitution,
    VerifierPackage,
    VerifierVerdict,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationContext,
    EscalationGateway,
    EscalationOutcome,
)
from dual_ai_orchestrator.persistence.event_store import EventStore

__all__ = [
    "Disposition",
    "PASSING_VERDICTS",
    "ESCALATING_VERDICTS",
    "StageNotVerifiedError",
    "VerificationOutcome",
    "VerificationOrchestrator",
]

Disposition = Literal["PROCEED", "CORRECTION", "ESCALATION"]

#: Verdicts that pass the review and let the stage proceed (R9.1). Only an
#: explicit ``supported`` clears the stage; everything else is a problem (R9.4).
PASSING_VERDICTS: frozenset[str] = frozenset({"supported"})

#: Verdicts that, by themselves, force escalation to a Human rather than an
#: automated correction loop (R9.4): a ``contradicted`` verdict signals a claim
#: that the evidence actively refutes (academic-integrity risk), which warrants
#: human attention rather than another Executor revision round.
ESCALATING_VERDICTS: frozenset[str] = frozenset({"contradicted"})


class StageNotVerifiedError(Exception):
    """Raised when advancing past a stage that has not completed review (R5.5/R9.1)."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class VerificationOutcome:
    """Result of one stage review (R9.1 / R9.4 / R9.5).

    Attributes
    ----------
    stage_id:
        The stage that was reviewed.
    package:
        The whitelisted :class:`VerifierPackage` the Verifier saw (built via the
        Evidence Firewall).
    verdict:
        The structured :class:`VerifierVerdict` the Verifier returned.
    passed:
        ``True`` iff the verdict is ``supported`` and the stage may proceed.
    disposition:
        ``PROCEED`` / ``CORRECTION`` / ``ESCALATION`` (R9.4).
    correction_directive:
        For a ``CORRECTION`` disposition, the corrective instruction for the
        Executor; ``None`` otherwise.
    claim_admission:
        The :class:`ClaimAdmission` for the reviewed claim (R9.5 hook).
    decision_event:
        The Decision_Ledger event recording this review (R9.4).
    escalation:
        For an ``ESCALATION`` routed through the Escalation_Gateway, the
        resulting :class:`EscalationOutcome`; ``None`` otherwise.
    """

    stage_id: str
    package: VerifierPackage
    verdict: VerifierVerdict
    passed: bool
    disposition: Disposition
    correction_directive: str | None
    claim_admission: ClaimAdmission
    decision_event: Event
    escalation: EscalationOutcome | None = None


class VerificationOrchestrator:
    """Sequences per-stage independent review and routes its outcome (Req 5.5/9.1/9.4).

    Parameters
    ----------
    evidence_firewall:
        Builds the whitelisted :class:`VerifierPackage` for each review (R9.3 /
        R30) so the Verifier never sees Executor narrative.
    verifier_role:
        The independent (memoryless) Verifier wrapper.
    event_store:
        Append-only store; review outcomes are appended here and project into
        the Decision_Ledger (R9.4).
    project_id / constitution_version:
        Provenance bound onto every appended event (R29.2).
    escalation_gateway:
        Optional deduplicating gateway used to raise an Incident for escalated
        problems (R9.4). When absent, an escalated problem still records a
        ``HUMAN_ESCALATED`` Decision_Ledger event.
    claim_guard:
        Optional :class:`ClaimGuard` (R9.5); a default instance is used when not
        supplied.
    """

    def __init__(
        self,
        *,
        evidence_firewall: EvidenceFirewall,
        verifier_role: VerifierRole,
        event_store: EventStore,
        project_id: str,
        constitution_version: int = 1,
        escalation_gateway: EscalationGateway | None = None,
        claim_guard: ClaimGuard | None = None,
    ) -> None:
        self._firewall = evidence_firewall
        self._verifier = verifier_role
        self._events = event_store
        self._project_id = project_id
        self._constitution_version = constitution_version
        self._escalation_gateway = escalation_gateway
        self._claim_guard = claim_guard or ClaimGuard()
        self._verified_stages: set[str] = set()

    # -- R5.5 / R9.1: review-before-advance gate ----------------------------
    def is_stage_verified(self, stage_id: str) -> bool:
        """Whether ``stage_id`` has completed its independent review (R5.5/R9.1)."""
        return stage_id in self._verified_stages

    def ensure_verified(self, stage_id: str) -> None:
        """Guard entry into the next stage: raise unless ``stage_id`` reviewed.

        The Orchestrator calls this before starting the stage that follows
        ``stage_id``; per R5.5 / R9.1 the next stage may not begin until the
        current stage's independent review has completed.
        """
        if stage_id not in self._verified_stages:
            raise StageNotVerifiedError(
                f"stage {stage_id!r} must complete an independent Verifier review "
                "before the next stage can begin (R5.5/R9.1)"
            )

    # -- disposition policy (R9.4) ------------------------------------------
    @staticmethod
    def classify_disposition(
        verdict: VerifierVerdict, claim_risk: ClaimRisk
    ) -> Disposition:
        """Deterministically classify a review outcome's disposition (R9.4).

        * ``supported`` -> ``PROCEED``.
        * a ``contradicted`` verdict, or *any* problem on a high-risk claim ->
          ``ESCALATION`` (human attention).
        * any other problem -> ``CORRECTION`` (Executor revision loop).
        """
        if verdict.verdict in PASSING_VERDICTS:
            return "PROCEED"
        if verdict.verdict in ESCALATING_VERDICTS or claim_risk is ClaimRisk.HIGH:
            return "ESCALATION"
        return "CORRECTION"

    # -- R9.1 / R9.4 / R9.5: run a stage review -----------------------------
    def verify_stage(
        self,
        *,
        stage_id: str,
        claim: ClaimUnderReview,
        evidence: Mapping[str, Any],
        constitution: ProjectConstitution,
        task_id: str | None = None,
        correlation_id: str | None = None,
        causation_id: str | None = None,
        human_approved: bool = False,
        escalation_context: EscalationContext | None = None,
        claim_id: str | None = None,
    ) -> VerificationOutcome:
        """Trigger + complete the independent review of a completed stage (R9.1).

        Builds the whitelisted package via the Evidence Firewall, runs the
        Verifier, classifies the disposition (R9.4), records the outcome to the
        Decision_Ledger and - for escalations - routes through the
        Escalation_Gateway when configured. Marks the stage as reviewed so the
        next stage may begin (R5.5 / R9.1).
        """
        # R9.3 / R30: the Verifier only ever sees the whitelisted projection.
        package = self._firewall.build_verifier_package(claim, evidence, constitution)
        verdict = self._verifier.verify(package)

        disposition = self.classify_disposition(verdict, claim.risk)
        passed = disposition == "PROCEED"

        # R9.5 hook: report whether the reviewed claim may enter a subsequent
        # Artifact as a proven conclusion.
        admission = self._claim_guard.admit_claim(
            claim_id=claim_id or claim.claim_under_review,
            asserted_level=claim.claim_level,
            verdict=verdict,
            human_approved=human_approved,
        )

        corr = correlation_id or f"verify:{stage_id}"
        correction_directive: str | None = None
        escalation: EscalationOutcome | None = None

        if disposition == "PROCEED":
            decision_event = self._record_decision(
                EventType.DECISION_APPROVED,
                stage_id=stage_id,
                verdict=verdict,
                task_id=task_id,
                correlation_id=corr,
                causation_id=causation_id,
                extra={"claim_admitted": admission.admitted},
            )
        elif disposition == "CORRECTION":
            correction_directive = self._build_correction_directive(stage_id, verdict)
            decision_event = self._record_decision(
                EventType.EVIDENCE_REQUIRED,
                stage_id=stage_id,
                verdict=verdict,
                task_id=task_id,
                correlation_id=corr,
                causation_id=causation_id,
                extra={"correction_directive": correction_directive},
            )
        else:  # ESCALATION
            decision_event = self._record_decision(
                EventType.HUMAN_ESCALATED,
                stage_id=stage_id,
                verdict=verdict,
                task_id=task_id,
                correlation_id=corr,
                causation_id=causation_id,
                extra={"escalated": True},
            )
            if self._escalation_gateway is not None and escalation_context is not None:
                escalation = self._escalation_gateway.escalate_deduplicated(
                    escalation_context
                )

        # R5.5 / R9.1: the stage's review has now completed; the next stage may
        # begin. The gate records completion regardless of disposition - a
        # problem routes a correction / escalation but the review itself is done.
        self._verified_stages.add(stage_id)

        return VerificationOutcome(
            stage_id=stage_id,
            package=package,
            verdict=verdict,
            passed=passed,
            disposition=disposition,
            correction_directive=correction_directive,
            claim_admission=admission,
            decision_event=decision_event,
            escalation=escalation,
        )

    # -- internals -----------------------------------------------------------
    @staticmethod
    def _build_correction_directive(stage_id: str, verdict: VerifierVerdict) -> str:
        return (
            f"Verifier review of stage {stage_id!r} returned "
            f"'{verdict.verdict}'. Revise the stage output: address the "
            f"falsification condition ({verdict.falsification_condition!r}) and "
            f"consider the simpler explanation ({verdict.simpler_explanations!r}) "
            "before resubmitting (R9.4)."
        )

    def _record_decision(
        self,
        event_type: EventType,
        *,
        stage_id: str,
        verdict: VerifierVerdict,
        task_id: str | None,
        correlation_id: str,
        causation_id: str | None,
        extra: dict | None = None,
    ) -> Event:
        payload: dict = {
            "stage_id": stage_id,
            "verdict": verdict.verdict,
            "proven_claim_level": verdict.proven_claim_level.value,
            "simpler_explanations": verdict.simpler_explanations,
            "falsification_condition": verdict.falsification_condition,
        }
        if extra:
            payload.update(extra)
        event = Event(
            event_id=_event_id(stage_id, event_type),
            project_id=self._project_id,
            task_id=task_id,
            event_type=event_type,
            payload_json=payload,
            created_at=_now(),
            actor_type="verifier",
            actor_id="verifier",
            constitution_version=self._constitution_version,
            correlation_id=correlation_id,
            causation_id=causation_id,
        )
        return self._events.append(event)


def _event_id(stage_id: str, event_type: EventType) -> str:
    return f"verify-{stage_id}-{event_type.value}-{uuid.uuid4().hex[:8]}"
