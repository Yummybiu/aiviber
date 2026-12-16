"""ConstitutionManager: change-request grading & protected-field interception (task 11.4).

Implements Requirement 29's change-request flow (R29.3-R29.7) and its linkage to
R2.9. A :class:`ConstitutionManager` is a **deterministic control-plane**
component: it performs **no AI call** and imports no Provider SDK. It decides
*who may approve a constitution change*, never letting an AI role self-approve a
change to a Protected_Constitution_Field.

Responsibilities
----------------
* **Deterministic grading (R29.3)** - :func:`classify_change_type` maps a change
  request's ``target_fields`` (and declared hint) to exactly one of six change
  types: ``wording_refinement`` / ``execution_constraint`` / ``budget_change`` /
  ``primary_claim_change`` / ``publication_target_change`` /
  ``academic_boundary_change``.
* **Protected-field interception (R29.4, core invariant; links R2.9)** - any
  request touching ``central_question`` / ``primary_claim`` /
  ``publication_target`` / ``ethics_policy`` is **never auto-applied and never
  AI-approvable**; it is held ``pending`` and escalated to a Human. Only an
  explicit Human approval may apply it.
* **Low-risk auto-approval (R29.5)** - ``wording_refinement`` and within-threshold
  ``execution_constraint`` (and within-threshold ``budget_change``), provided they
  touch no protected field, may be auto-approved by the Supervisor.
* **High-risk / over-threshold escalation (R29.6)** - ``primary_claim_change`` /
  ``publication_target_change`` / ``academic_boundary_change`` / over-threshold
  ``budget_change`` are escalated to a Human and not applied before approval.
* **Audit (R29.7)** - every submission and every human approval / rejection
  appends a ``CONSTITUTION_CHANGE_REQUEST`` event (carrying change type, actor and
  result) to the unified event stream.

Escalation boundary (design "升级走接口边界"): this manager does **not**
re-implement the Escalation_Gateway (task 8). When a request must go to a Human
it returns ``disposition="escalate_human"`` together with the
:class:`~dual_ai_orchestrator.control_plane.escalation_gateway.EscalationCategory`
and ``cause_signature`` an orchestrator passes to
``EscalationGateway.escalate_deduplicated`` at the interface boundary.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from dual_ai_orchestrator.common.models import (
    PROTECTED_CONSTITUTION_FIELDS,
    ActorRef,
    ConstitutionChangeRequest,
    Event,
    EventType,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import EscalationCategory
from dual_ai_orchestrator.persistence.constitution_repository import (
    ConstitutionChangeRequestRepository,
    ConstitutionService,
)
from dual_ai_orchestrator.persistence.event_store import EventStore

ChangeType = Literal[
    "wording_refinement",
    "execution_constraint",
    "budget_change",
    "primary_claim_change",
    "publication_target_change",
    "academic_boundary_change",
]

Disposition = Literal["auto_approved", "escalate_human"]

#: AI role types that may *never* self-approve a protected-field change (R29.4).
AI_ACTOR_TYPES: frozenset[str] = frozenset({"executor", "supervisor", "verifier"})

#: Protected fields ordered by escalation risk; the highest-risk present field
#: supplies the ``cause_signature`` for de-duplication (design 子系统 5 table).
_PROTECTED_RISK_ORDER: tuple[str, ...] = (
    "primary_claim",
    "publication_target",
    "central_question",
    "ethics_policy",
)

#: Change types that always require Human approval (R29.6) - they inherently
#: alter the project's claim / publication / academic boundary.
_ALWAYS_ESCALATE_TYPES: frozenset[ChangeType] = frozenset(
    {"primary_claim_change", "publication_target_change", "academic_boundary_change"}
)

#: Change types that are auto-approvable by the Supervisor only when within the
#: preset threshold and touching no protected field (R29.5).
_THRESHOLD_GATED_TYPES: frozenset[ChangeType] = frozenset(
    {"execution_constraint", "budget_change"}
)


def classify_change_type(
    target_fields: list[str] | tuple[str, ...],
    declared_type: ChangeType | str | None = None,
) -> ChangeType:
    """Deterministically grade a change request into one of six types (R29.3).

    A protected field always determines the type (so a request can never hide a
    protected change behind a benign ``wording_refinement`` label):

    * ``primary_claim`` -> ``primary_claim_change``
    * ``publication_target`` -> ``publication_target_change``
    * ``central_question`` / ``ethics_policy`` -> ``academic_boundary_change``

    Otherwise the declared low-risk type is honoured when valid, falling back to
    a field-derived type (``identity`` -> ``wording_refinement``; ``priority`` /
    ``resource_constraints`` / ``claim_policy`` -> ``execution_constraint``).
    """
    fields = set(target_fields)
    if "primary_claim" in fields:
        return "primary_claim_change"
    if "publication_target" in fields:
        return "publication_target_change"
    if "central_question" in fields or "ethics_policy" in fields:
        return "academic_boundary_change"

    # No protected field: honour a valid declared low-risk type.
    if declared_type in ("wording_refinement", "execution_constraint", "budget_change"):
        return declared_type  # type: ignore[return-value]

    # Field-derived fallback for non-protected fields.
    if "identity" in fields:
        return "wording_refinement"
    return "execution_constraint"


def _protected_fields_touched(target_fields: list[str] | tuple[str, ...]) -> list[str]:
    """Return protected fields in the request, ordered by escalation risk."""
    touched = set(target_fields) & PROTECTED_CONSTITUTION_FIELDS
    return [f for f in _PROTECTED_RISK_ORDER if f in touched]


@dataclass(frozen=True, slots=True)
class ChangeOutcome:
    """Result of submitting a constitution change request (R29.3-R29.7).

    Attributes
    ----------
    ccr_id / change_type:
        The request id and its deterministically graded type.
    disposition:
        ``"auto_approved"`` when the Supervisor may apply it within threshold;
        ``"escalate_human"`` when it must go to a Human (held ``pending``).
    applied:
        Whether the change is approved-for-application now. ``True`` only for an
        auto-approved low-risk non-protected change. A protected / high-risk
        change is never ``applied`` here (R29.4 / R29.6).
    touches_protected:
        Whether any Protected_Constitution_Field is targeted (R29.4).
    escalation_category / cause_signature:
        Interface-boundary inputs for ``EscalationGateway.escalate_deduplicated``
        when ``disposition == "escalate_human"``; ``None`` for auto-approval.
    approval:
        The approval status written to the CCR row (``auto_approved`` / ``pending``).
    event:
        The appended ``CONSTITUTION_CHANGE_REQUEST`` event (R29.7).
    reason:
        Human-readable explanation of the disposition.
    """

    ccr_id: str
    change_type: ChangeType
    disposition: Disposition
    applied: bool
    touches_protected: bool
    escalation_category: EscalationCategory | None
    cause_signature: str | None
    approval: Literal["auto_approved", "pending"]
    event: Event
    reason: str


@dataclass(frozen=True, slots=True)
class ApprovalResult:
    """Result of an approval attempt against a pending change request.

    ``approved`` is ``True`` only when a Human approves. An AI role attempting to
    approve a protected-field change is denied (``approved=False``,
    ``denied_reason`` set) and the protected field stays unchanged (R29.4).
    """

    ccr_id: str
    approved: bool
    approval: Literal["human_approved", "rejected", "pending"]
    denied_reason: str | None
    event: Event | None


class ConstitutionManager:
    """Deterministic constitution change-request manager (Req 29; links R2.9).

    Wraps the append-only :class:`EventStore`, a
    :class:`ConstitutionChangeRequestRepository` for CCR rows and a
    :class:`ConstitutionService` to read the effective constitution version that
    every event must bind (R29.2). Performs no AI call.
    """

    def __init__(
        self,
        event_store: EventStore,
        ccr_repository: ConstitutionChangeRequestRepository,
        constitution_service: ConstitutionService,
    ) -> None:
        self._events = event_store
        self._ccr_repo = ccr_repository
        self._constitutions = constitution_service

    # -- effective version (R29.1 / R29.2) ---------------------------------
    def effective_version(self, project_id: str) -> int:
        """Current effective constitution version for event binding (R29.2).

        Falls back to ``1`` when no constitution is persisted yet, so the
        immutable Event (which requires ``constitution_version >= 1``) stays
        valid even before the first constitution row exists.
        """
        version = self._constitutions.effective_version(project_id)
        return version if version is not None else 1

    # -- R29.3 / R29.4 / R29.5 / R29.6 / R29.7 submission -------------------
    def submit_change_request(
        self,
        ccr: ConstitutionChangeRequest,
        *,
        within_threshold: bool = False,
        now: datetime | None = None,
    ) -> ChangeOutcome:
        """Grade, intercept, dispose and record a constitution change request.

        The declared ``ccr.change_type`` is treated only as a hint; the type is
        re-derived deterministically from ``target_fields`` (R29.3) so a
        protected change can never masquerade as benign. Protected-field
        requests are held ``pending`` and escalated (R29.4); low-risk
        non-protected requests are auto-approved when ``within_threshold`` (and
        always for ``wording_refinement``, R29.5); everything else is escalated
        to a Human (R29.6). A ``CONSTITUTION_CHANGE_REQUEST`` event is appended
        either way (R29.7).
        """
        at = now or datetime.now(timezone.utc)
        change_type = classify_change_type(ccr.target_fields, ccr.change_type)
        protected = _protected_fields_touched(ccr.target_fields)
        touches_protected = bool(protected)

        disposition, applied, category, cause_sig, reason = self._dispose(
            change_type=change_type,
            protected=protected,
            within_threshold=within_threshold,
        )
        approval: Literal["auto_approved", "pending"] = (
            "auto_approved" if disposition == "auto_approved" else "pending"
        )

        # Persist the CCR row with the *derived* type and approval status.
        stored = ConstitutionChangeRequest(
            ccr_id=ccr.ccr_id,
            project_id=ccr.project_id,
            target_fields=list(ccr.target_fields),
            change_type=change_type,
            proposed_by=ccr.proposed_by,
            approval=approval,
        )
        self._ccr_repo.insert(stored, created_at=at.isoformat())

        event = self._append_event(
            ccr=stored,
            created_at=at,
            payload={
                "ccr_id": stored.ccr_id,
                "change_type": change_type,
                "target_fields": list(ccr.target_fields),
                "proposed_by": stored.proposed_by.model_dump(),
                "touches_protected": touches_protected,
                "disposition": disposition,
                "result": approval,
                "approver": "supervisor" if disposition == "auto_approved" else None,
            },
            actor=stored.proposed_by,
        )

        return ChangeOutcome(
            ccr_id=stored.ccr_id,
            change_type=change_type,
            disposition=disposition,
            applied=applied,
            touches_protected=touches_protected,
            escalation_category=category,
            cause_signature=cause_sig,
            approval=approval,
            event=event,
            reason=reason,
        )

    def _dispose(
        self,
        *,
        change_type: ChangeType,
        protected: list[str],
        within_threshold: bool,
    ) -> tuple[Disposition, bool, EscalationCategory | None, str | None, str]:
        """Pure disposition rule table (R29.4 / R29.5 / R29.6)."""
        # R29.4 core invariant: any protected-field change escalates, never
        # auto-applies, and is never AI-approvable.
        if protected:
            return (
                "escalate_human",
                False,
                EscalationCategory.CONSTITUTION_PROTECTED_CHANGE,
                protected[0],  # highest-risk protected field name
                f"protected field(s) {protected} require explicit Human approval (R29.4)",
            )

        # R29.6: high-risk change types always escalate (these would normally
        # touch a protected field, but escalate even if reached without one).
        if change_type in _ALWAYS_ESCALATE_TYPES:
            return (
                "escalate_human",
                False,
                None,
                None,
                f"{change_type} requires Human approval (R29.6)",
            )

        # R29.5 / R29.6: threshold-gated types auto-approve only within threshold.
        if change_type in _THRESHOLD_GATED_TYPES:
            if within_threshold:
                return (
                    "auto_approved",
                    True,
                    None,
                    None,
                    f"within-threshold {change_type} auto-approved by Supervisor (R29.5)",
                )
            return (
                "escalate_human",
                False,
                None,
                None,
                f"over-threshold {change_type} requires Human approval (R29.6)",
            )

        # wording_refinement: always low-risk, auto-approvable (R29.5).
        return (
            "auto_approved",
            True,
            None,
            None,
            "wording_refinement auto-approved by Supervisor (R29.5)",
        )

    # -- R29.4 approval guard + R29.7 audit ---------------------------------
    def attempt_approval(
        self,
        ccr_id: str,
        approver: ActorRef,
        *,
        approved: bool = True,
        now: datetime | None = None,
    ) -> ApprovalResult:
        """Apply an approval / rejection to a pending change request (R29.4 / R29.7).

        Core invariant (R29.4): an AI role (executor / supervisor / verifier) may
        **never** approve a change touching a Protected_Constitution_Field - such
        an attempt is denied, the field stays unchanged and no approving event is
        written. A Human may approve or reject; either outcome appends a
        ``CONSTITUTION_CHANGE_REQUEST`` event recording the approver and result
        (R29.7).
        """
        at = now or datetime.now(timezone.utc)
        ccr = self._ccr_repo.get(ccr_id)
        if ccr is None:
            raise LookupError(f"constitution change request not found: {ccr_id!r}")

        protected = _protected_fields_touched(ccr.target_fields)

        # R29.4: AI roles cannot approve protected-field changes.
        if protected and approver.actor_type in AI_ACTOR_TYPES:
            reason = (
                f"AI role {approver.actor_type!r} may not approve protected field(s) "
                f"{protected}; only a Human may (R29.4)"
            )
            return ApprovalResult(
                ccr_id=ccr_id,
                approved=False,
                approval=ccr.approval if ccr.approval in ("pending", "rejected") else "pending",
                denied_reason=reason,
                event=None,
            )

        result_status: Literal["human_approved", "rejected"] = (
            "human_approved" if approved else "rejected"
        )
        self._ccr_repo.set_approval(ccr_id, result_status)
        event = self._append_event(
            ccr=ccr,
            created_at=at,
            payload={
                "ccr_id": ccr_id,
                "change_type": ccr.change_type,
                "target_fields": list(ccr.target_fields),
                "result": result_status,
                "approver": approver.actor_type,
                "approver_id": approver.actor_id,
            },
            actor=approver,
        )
        return ApprovalResult(
            ccr_id=ccr_id,
            approved=approved,
            approval=result_status,
            denied_reason=None,
            event=event,
        )

    # -- internal: append a CONSTITUTION_CHANGE_REQUEST event ---------------
    def _append_event(
        self,
        *,
        ccr: ConstitutionChangeRequest,
        created_at: datetime,
        payload: dict,
        actor: ActorRef,
    ) -> Event:
        event = Event(
            event_id=uuid.uuid4().hex,
            project_id=ccr.project_id,
            task_id=None,
            event_type=EventType.CONSTITUTION_CHANGE_REQUEST,
            payload_json=payload,
            created_at=created_at,
            actor_type=actor.actor_type,
            actor_id=actor.actor_id,
            constitution_version=self.effective_version(ccr.project_id),
            correlation_id=f"ccr:{ccr.ccr_id}",
            causation_id=None,
        )
        return self._events.append(event)


__all__ = [
    "ChangeType",
    "Disposition",
    "AI_ACTOR_TYPES",
    "classify_change_type",
    "ChangeOutcome",
    "ApprovalResult",
    "ConstitutionManager",
]
