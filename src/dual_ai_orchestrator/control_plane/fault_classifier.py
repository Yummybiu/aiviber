"""Deterministic fault grading L0-L3 rule table (spec task 4.4).

This module is **pure deterministic control-plane logic**. It performs no AI
calls, imports no Provider SDK, and makes no semantic judgement: an observed
fault is mapped to exactly one :class:`~dual_ai_orchestrator.common.models.FaultSeverity`
(L0-L3) and one :class:`FaultDisposition` by a static rule table. This realises
design.md "决策 5：故障分级 L0–L3 与恢复策略判定" and Requirement 12.

Severity tiers (Requirement 12, design decision 5):

* **L0** - occasional timeout / brief network jitter / single parse failure /
  single 429: auto-absorbed, log only (R12.1).
* **L1** - auto-recoverable but must be recorded: backoff+jitter retry / refresh
  connection / replay a side-effect-free request / switch backup endpoint
  (R12.2).
* **L2** - must degrade and notify: switch to a backup model, budget near
  threshold, GPU insufficient -> non-GPU queue, online-search failure pauses
  literature conclusions (R12.3) -> ``DEGRADED_RUNNING``.
* **L3** - must pause and immediately request a human: balance exhausted,
  repeated auth failure, all backups unavailable, disk full, critical data
  loss, A/B non-convergence, preparing an irreversible op, possibly contaminated
  result, needs top-up / GPU purchase / permission change (R12.4) ->
  ``PAUSED_NEEDS_HUMAN`` + Incident_Package.

Disposition recording (R12.5): every disposition - **including L0** - is written
to the unified event stream as an ``INCIDENT_CREATED`` event carrying the
severity, cause and disposition, so it projects into the read-only
``incident_ledger`` view (Req 33). Recording reuses the existing
:class:`~dual_ai_orchestrator.persistence.event_store.EventStore`; this module
never modifies the events table directly.

Recovery *execution* (backoff/circuit-breaker/backup switch/escalation) and the
task state transitions are **out of scope** here - they are implemented by spec
task 4.5 (recovery strategy) and task 8 (Escalation_Gateway). This module only
provides the deterministic classification and its faithful recording.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from dual_ai_orchestrator.common.models import Event, EventType, FaultSeverity
from dual_ai_orchestrator.persistence.event_store import EventStore

__all__ = [
    "FaultType",
    "FaultDisposition",
    "FaultSignal",
    "FaultClassification",
    "TRANSIENT_FAULT_TYPES",
    "FAULT_SEVERITY_RULES",
    "classify_fault",
    "classify",
    "build_fault_event",
    "FaultRecorder",
]


class FaultType(str, Enum):
    """The deterministic, mechanically-observable fault categories (R4.3 / R12).

    Each member maps the operational fault signals named in Requirement 12 and
    the design fault-injection catalog to a single, unambiguous category. The
    *transient* members (see :data:`TRANSIENT_FAULT_TYPES`) are L0 on a single
    occurrence and L1 when recurring; all other members map to a fixed severity
    via :data:`FAULT_SEVERITY_RULES`.
    """

    # --- transient: L0 single / L1 recurring (R12.1 / R12.2) -----------------
    TIMEOUT = "TIMEOUT"  # occasional API timeout
    NETWORK_JITTER = "NETWORK_JITTER"  # brief network wobble
    PARSE_FAILURE = "PARSE_FAILURE"  # single parse failure
    RATE_LIMIT = "RATE_LIMIT"  # HTTP 429

    # --- L1: auto-recoverable but must be recorded (R12.2 / R13.1 / R13.3) ----
    NETWORK_ERROR = "NETWORK_ERROR"  # connection error -> replay/refresh
    ENDPOINT_FAILOVER = "ENDPOINT_FAILOVER"  # switch backup endpoint
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"  # one provider down -> retry/switch

    # --- L2: degrade and notify (R12.3 / R13.5 / R13.9) ----------------------
    MODEL_FALLBACK = "MODEL_FALLBACK"  # switch to a backup model
    BUDGET_THRESHOLD_DEGRADED = "BUDGET_THRESHOLD_DEGRADED"  # budget near 90%
    GPU_INSUFFICIENT = "GPU_INSUFFICIENT"  # GPU short -> non-GPU queue
    ONLINE_SEARCH_FAILURE = "ONLINE_SEARCH_FAILURE"  # pauses literature update

    # --- L3: pause and request a human (R12.4 / R13.6) -----------------------
    BALANCE_EXHAUSTED = "BALANCE_EXHAUSTED"  # API balance exhausted
    AUTH_FAILURE = "AUTH_FAILURE"  # repeated auth failure / key invalid
    ALL_BACKUPS_UNAVAILABLE = "ALL_BACKUPS_UNAVAILABLE"  # every backup down
    DISK_FULL = "DISK_FULL"  # disk full
    CRITICAL_DATA_LOSS = "CRITICAL_DATA_LOSS"  # critical data path lost
    NONCONVERGENCE = "NONCONVERGENCE"  # A & B fail to converge
    IRREVERSIBLE_OPERATION_PENDING = "IRREVERSIBLE_OPERATION_PENDING"  # about to do irreversible
    RESULT_CONTAMINATION = "RESULT_CONTAMINATION"  # result possibly contaminated
    NEEDS_RESOURCE_PROVISION = "NEEDS_RESOURCE_PROVISION"  # needs top-up / GPU / permission
    BUDGET_HARD_STOP = "BUDGET_HARD_STOP"  # budget reached 100%


class FaultDisposition(str, Enum):
    """The deterministic high-level disposition implied by a severity tier.

    These are the *handling category* labels (not the concrete recovery actions,
    which are spec task 4.5). They are recorded alongside the severity so the
    Incident_Ledger faithfully reflects how each fault was handled (R12.5).
    """

    AUTO_ABSORB_LOG_ONLY = "auto_absorb_log_only"  # L0 (R12.1)
    AUTO_RECOVER_WITH_RECORD = "auto_recover_with_record"  # L1 (R12.2)
    DEGRADE_AND_NOTIFY = "degrade_and_notify"  # L2 (R12.3)
    PAUSE_AND_ESCALATE = "pause_and_escalate"  # L3 (R12.4)


#: Transient faults: L0 on a single/occasional occurrence, L1 when recurring.
TRANSIENT_FAULT_TYPES: frozenset[FaultType] = frozenset(
    {
        FaultType.TIMEOUT,
        FaultType.NETWORK_JITTER,
        FaultType.PARSE_FAILURE,
        FaultType.RATE_LIMIT,
    }
)

#: Fixed severity for every non-transient fault type (transient ones are
#: resolved by :func:`classify_fault` using the occurrence count).
FAULT_SEVERITY_RULES: dict[FaultType, FaultSeverity] = {
    # L1 - auto-recoverable but recorded.
    FaultType.NETWORK_ERROR: FaultSeverity.L1,
    FaultType.ENDPOINT_FAILOVER: FaultSeverity.L1,
    FaultType.PROVIDER_UNAVAILABLE: FaultSeverity.L1,
    # L2 - degrade and notify.
    FaultType.MODEL_FALLBACK: FaultSeverity.L2,
    FaultType.BUDGET_THRESHOLD_DEGRADED: FaultSeverity.L2,
    FaultType.GPU_INSUFFICIENT: FaultSeverity.L2,
    FaultType.ONLINE_SEARCH_FAILURE: FaultSeverity.L2,
    # L3 - pause and request a human.
    FaultType.BALANCE_EXHAUSTED: FaultSeverity.L3,
    FaultType.AUTH_FAILURE: FaultSeverity.L3,
    FaultType.ALL_BACKUPS_UNAVAILABLE: FaultSeverity.L3,
    FaultType.DISK_FULL: FaultSeverity.L3,
    FaultType.CRITICAL_DATA_LOSS: FaultSeverity.L3,
    FaultType.NONCONVERGENCE: FaultSeverity.L3,
    FaultType.IRREVERSIBLE_OPERATION_PENDING: FaultSeverity.L3,
    FaultType.RESULT_CONTAMINATION: FaultSeverity.L3,
    FaultType.NEEDS_RESOURCE_PROVISION: FaultSeverity.L3,
    FaultType.BUDGET_HARD_STOP: FaultSeverity.L3,
}

#: The deterministic severity -> disposition mapping (design decision 5).
_DISPOSITION_BY_SEVERITY: dict[FaultSeverity, FaultDisposition] = {
    FaultSeverity.L0: FaultDisposition.AUTO_ABSORB_LOG_ONLY,
    FaultSeverity.L1: FaultDisposition.AUTO_RECOVER_WITH_RECORD,
    FaultSeverity.L2: FaultDisposition.DEGRADE_AND_NOTIFY,
    FaultSeverity.L3: FaultDisposition.PAUSE_AND_ESCALATE,
}


@dataclass(frozen=True, slots=True)
class FaultSignal:
    """An observed runtime fault to be graded (deterministic input).

    Attributes
    ----------
    fault_type:
        The mechanically-observed fault category.
    occurrence_count:
        How many times this fault has been seen in the current window. For a
        :data:`transient <TRANSIENT_FAULT_TYPES>` fault a single occurrence
        (``<= 1``) is L0 and a recurring one (``> 1``) is L1. Ignored for
        non-transient types (which have a fixed severity). Must be ``>= 1``.
    cause:
        A short human-readable cause description recorded to the Incident_Ledger
        (R12.5). Defaults to the fault type's value when omitted.
    detail:
        Optional extra context persisted verbatim into the event payload.
    """

    fault_type: FaultType
    occurrence_count: int = 1
    cause: str | None = None
    detail: dict | None = None

    def __post_init__(self) -> None:
        if self.occurrence_count < 1:
            raise ValueError("occurrence_count must be >= 1")


@dataclass(frozen=True, slots=True)
class FaultClassification:
    """The deterministic result of grading a :class:`FaultSignal`.

    ``requires_escalation`` is ``True`` exactly for L3 (the only tier that
    pauses the task and sends an Incident_Package). ``requires_degraded`` is
    ``True`` exactly for L2. Neither this object nor :func:`classify` performs
    the state transition or escalation - they only describe the deterministic
    verdict (recovery execution is spec task 4.5).
    """

    fault_type: FaultType
    severity: FaultSeverity
    disposition: FaultDisposition
    cause: str
    requires_escalation: bool
    requires_degraded: bool


def classify_fault(signal: FaultSignal) -> FaultSeverity:
    """Map a :class:`FaultSignal` to exactly one :class:`FaultSeverity` (R4.3 / R12).

    Pure and total over all :class:`FaultType` members:

    * a :data:`transient <TRANSIENT_FAULT_TYPES>` fault is **L0** on a single
      occurrence and **L1** when recurring (``occurrence_count > 1``);
    * every other fault type has a fixed severity from
      :data:`FAULT_SEVERITY_RULES`.
    """
    if signal.fault_type in TRANSIENT_FAULT_TYPES:
        return FaultSeverity.L0 if signal.occurrence_count <= 1 else FaultSeverity.L1
    return FAULT_SEVERITY_RULES[signal.fault_type]


def classify(signal: FaultSignal) -> FaultClassification:
    """Grade ``signal`` into a full :class:`FaultClassification` (severity + disposition)."""
    severity = classify_fault(signal)
    disposition = _DISPOSITION_BY_SEVERITY[severity]
    cause = signal.cause if signal.cause is not None else signal.fault_type.value
    return FaultClassification(
        fault_type=signal.fault_type,
        severity=severity,
        disposition=disposition,
        cause=cause,
        requires_escalation=severity is FaultSeverity.L3,
        requires_degraded=severity is FaultSeverity.L2,
    )


def build_fault_event(
    classification: FaultClassification,
    *,
    project_id: str,
    task_id: str | None,
    constitution_version: int = 1,
    correlation_id: str,
    causation_id: str | None = None,
    actor_id: str = "runtime_governor",
    event_id: str | None = None,
    created_at: datetime | None = None,
    detail: dict | None = None,
) -> Event:
    """Build the immutable ``INCIDENT_CREATED`` Event recording a disposition (R12.5).

    The event payload carries the severity, fault type, cause and disposition so
    the read-only ``incident_ledger`` projection (Req 33) faithfully reflects how
    the fault was graded and handled. ``actor_type`` is fixed to
    ``"control_plane"`` because grading is a deterministic control-plane act with
    no AI involvement.
    """
    payload: dict = {
        "fault_type": classification.fault_type.value,
        "severity": classification.severity.value,
        "disposition": classification.disposition.value,
        "cause": classification.cause,
        "requires_escalation": classification.requires_escalation,
        "requires_degraded": classification.requires_degraded,
    }
    if detail is not None:
        payload["detail"] = detail

    return Event(
        event_id=event_id or uuid.uuid4().hex,
        project_id=project_id,
        task_id=task_id,
        event_type=EventType.INCIDENT_CREATED,
        payload_json=payload,
        created_at=created_at or datetime.now(timezone.utc),
        actor_type="control_plane",
        actor_id=actor_id,
        constitution_version=constitution_version,
        correlation_id=correlation_id,
        causation_id=causation_id,
    )


@dataclass(frozen=True, slots=True)
class FaultRecorder:
    """Classifies a fault and records its disposition to the event stream (R12.5).

    Thin, deterministic wrapper over an
    :class:`~dual_ai_orchestrator.persistence.event_store.EventStore`: it grades
    the signal, appends one ``INCIDENT_CREATED`` event (which projects into the
    ``incident_ledger``) and returns both the classification and the persisted
    event. Reusing the EventStore keeps all writes append-only (Req 33); on a
    write failure the EventStore raises and no partial state survives (R33.7).
    """

    event_store: EventStore

    def record(
        self,
        signal: FaultSignal,
        *,
        project_id: str,
        task_id: str | None,
        correlation_id: str,
        constitution_version: int = 1,
        causation_id: str | None = None,
        actor_id: str = "runtime_governor",
        event_id: str | None = None,
        created_at: datetime | None = None,
    ) -> tuple[FaultClassification, Event]:
        """Grade ``signal`` and append its disposition as an ``INCIDENT_CREATED`` event."""
        classification = classify(signal)
        event = build_fault_event(
            classification,
            project_id=project_id,
            task_id=task_id,
            constitution_version=constitution_version,
            correlation_id=correlation_id,
            causation_id=causation_id,
            actor_id=actor_id,
            event_id=event_id,
            created_at=created_at,
            detail=signal.detail,
        )
        persisted = self.event_store.append(event)
        return classification, persisted
