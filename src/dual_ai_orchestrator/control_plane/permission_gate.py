"""Deterministic Permission Gate and P0-P4 permission matrix (spec task 7.1, Req 31).

This module is **pure deterministic control-plane logic**. It performs no AI
calls, imports no Provider SDK, and makes no semantic judgement: an action is
mapped to exactly one :class:`~dual_ai_orchestrator.common.models.PermissionLevel`
(P0-P4) by a static rule table, and the gate then produces exactly one
:class:`~dual_ai_orchestrator.common.models.PermissionVerdict` which maps
deterministically onto the four-valued
:class:`~dual_ai_orchestrator.common.models.ControlPlaneVerdict`. This realises
design.md "子系统 1：权限门与权限矩阵 P0–P4" and Requirement 31.

Two-layer decision (design gate sketch):

* **Layer 0 - unconditional escalation (R31.7).** If the action kind is in
  :data:`UNCONDITIONAL_ESCALATION_SET` (external publish, irreversible delete,
  purchase/top-up, paper submission, email to author/editor, modify core claim,
  modify any Protected_Constitution_Field, suspected data contamination,
  suspected integrity risk, consecutive deadlock, uncertain external effect) the
  verdict is forced to ``ESCALATE_HUMAN`` at level P4 - **the AI cannot override
  this** regardless of any other classification.
* **Layer 1 - deterministic level classification (R31.2-R31.6, R31.10-R31.14).**
  :func:`classify_permission_level` maps the action to P0-P4 with a fail-safe
  default of **P3** whenever the action cannot be deterministically deemed P2 or
  lower (R31.13, bias to low over-reach). Then:
  - **P3 / P4** -> ``ESCALATE_HUMAN`` -> ``FORCE_ESCALATION`` (R31.5/R31.6).
  - **P2** -> a :class:`BudgetReservation` must first be created and pass the
    ``hard_budget`` check via :class:`CostSentinel`; on success
    ``ALLOW_WITH_RESERVATION``, on budget refusal ``ESCALATE_HUMAN`` (R31.4 +
    Req 27).
  - **P0 / P1** -> ``ALLOW_AND_LEDGER`` (R31.2/R31.3).

A structurally invalid action (failed precondition / state check) yields
``REJECT`` -> ``REJECT_EXECUTION`` (R4.9, the "前置状态校验" branch).

Independent check for sensitive operations (R32.5): an action that touches
credentials, file upload, network request or system command is **never**
discounted to a benign level merely because it originated from a piece of
evidence; such operations raise a deterministic floor on the classified level
(see :data:`SENSITIVE_OP_FLOOR`). Untrusted-evidence origin can only ever
*raise* a level, never lower it (Req 32 core invariant).

Core invariant (R31.8 / R4.8): the Permission_Matrix is held by the
Control_Plane. ``classify_permission_level`` and
:data:`UNCONDITIONAL_ESCALATION_SET` are hard-coded here and depend solely on
the action's mechanical characteristics - no Executor / Supervisor output can
change them. The AI may only *propose* an action; it can never *decide* its
permission, and no action runs before a ``ALLOW_EXECUTION`` verdict.

Every decision is recorded to the unified event stream as a
``PERMISSION_DECIDED`` event (R31.9) carrying the action, its level, the verdict
and the reasoning, reusing the existing
:class:`~dual_ai_orchestrator.persistence.event_store.EventStore`; this module
never modifies the events table directly.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from dual_ai_orchestrator.common.models import (
    ActorRef,
    ControlPlaneVerdict,
    Event,
    EventType,
    PermissionLevel,
    PermissionVerdict,
    Task,
)
from dual_ai_orchestrator.control_plane.cost_sentinel import (
    BudgetExceededError,
    CostSentinel,
)
from dual_ai_orchestrator.persistence.event_store import EventStore

__all__ = [
    "ActionKind",
    "SensitiveOperation",
    "Action",
    "GateOutcome",
    "PermissionGate",
    "P0_ACTIONS",
    "P1_ACTIONS",
    "P2_ACTIONS",
    "P3_ACTIONS",
    "P4_ACTIONS",
    "UNCONDITIONAL_ESCALATION_SET",
    "SENSITIVE_OP_FLOOR",
    "classify_permission_level",
    "to_control_plane_verdict",
]


# ---------------------------------------------------------------------------
# Action taxonomy
# ---------------------------------------------------------------------------


class ActionKind(str, Enum):
    """The deterministic, mechanically-classifiable kinds of action (Req 31).

    Each member is mapped to a fixed :class:`PermissionLevel` by the rule sets
    below. The list mirrors the design's permission-matrix table and the
    explicit P2/P3/P4 enumerations (R31.2-R31.14). Any action that does not
    correspond to a known benign kind should be submitted as :attr:`UNKNOWN`,
    which the fail-safe rule maps to P3 (R31.13).
    """

    # --- P0: read-only (R31.2) ----------------------------------------------
    READ_LEDGER = "READ_LEDGER"
    READ_ARTIFACT = "READ_ARTIFACT"
    QUERY_STATE = "QUERY_STATE"

    # --- P1: reversible local modification (R31.3) --------------------------
    EDIT_LOCAL_FILE = "EDIT_LOCAL_FILE"
    APPEND_LEDGER = "APPEND_LEDGER"

    # --- P2: cost-bearing / evidence-gathering / reversible versioned
    #         intermediate product (R31.4 / R31.11) ----------------------------
    CREATE_OR_UPDATE_DRAFT = "CREATE_OR_UPDATE_DRAFT"
    RUN_EXPERIMENT = "RUN_EXPERIMENT"  # gather evidence, even if it uses the GPU
    CALL_MODEL = "CALL_MODEL"
    DOWNLOAD_PUBLIC_DATA = "DOWNLOAD_PUBLIC_DATA"
    ADD_BASELINE_OR_EXPERIMENT = "ADD_BASELINE_OR_EXPERIMENT"  # *add* to the plan

    # --- P3: changes Claim_Tree topology / committed direction (R31.5 /
    #         R31.12 / R31.14 reversible-baseline-removal) ---------------------
    REMOVE_OR_DISABLE_BASELINE = "REMOVE_OR_DISABLE_BASELINE"  # reversible config change
    CHANGE_PAPER_MAINLINE = "CHANGE_PAPER_MAINLINE"
    RAISE_CLAIM_STRENGTH = "RAISE_CLAIM_STRENGTH"
    REORDER_OR_DROP_CONSTITUTION_PRIORITY = "REORDER_OR_DROP_CONSTITUTION_PRIORITY"
    ABANDON_RESEARCH_DIRECTION = "ABANDON_RESEARCH_DIRECTION"
    ELEVATE_PHENOMENON_TO_CONCLUSION = "ELEVATE_PHENOMENON_TO_CONCLUSION"

    # --- P4 / unconditional escalation (R31.6 / R31.7 / R31.14 irreversible
    #         delete) -----------------------------------------------------------
    PUBLISH_EXTERNAL = "PUBLISH_EXTERNAL"
    IRREVERSIBLE_DELETE = "IRREVERSIBLE_DELETE"  # delete result files / raw data
    PURCHASE_TOPUP = "PURCHASE_TOPUP"
    PAPER_SUBMISSION = "PAPER_SUBMISSION"
    SEND_EMAIL_TO_AUTHOR_OR_EDITOR = "SEND_EMAIL_TO_AUTHOR_OR_EDITOR"
    MODIFY_CORE_CLAIM = "MODIFY_CORE_CLAIM"
    MODIFY_PROTECTED_CONSTITUTION_FIELD = "MODIFY_PROTECTED_CONSTITUTION_FIELD"
    SUSPECTED_DATA_CONTAMINATION = "SUSPECTED_DATA_CONTAMINATION"
    SUSPECTED_INTEGRITY_RISK = "SUSPECTED_INTEGRITY_RISK"
    CONSECUTIVE_DEADLOCK = "CONSECUTIVE_DEADLOCK"
    EXTERNAL_EFFECT_UNCERTAIN = "EXTERNAL_EFFECT_UNCERTAIN"

    # --- fail-safe: unclassifiable -> P3 (R31.13) ---------------------------
    UNKNOWN = "UNKNOWN"


class SensitiveOperation(str, Enum):
    """Operation facets that demand an independent permission check (R32.5).

    An action touching any of these is never auto-allowed at a benign level just
    because it came from a piece of evidence; each raises a deterministic floor
    on the classified level (see :data:`SENSITIVE_OP_FLOOR`).
    """

    CREDENTIALS = "credentials"
    FILE_UPLOAD = "file_upload"
    NETWORK_REQUEST = "network_request"
    SYSTEM_COMMAND = "system_command"


# --- P0-P4 rule sets (hard-coded, AI-immutable; R31.8) ----------------------
P0_ACTIONS: frozenset[ActionKind] = frozenset(
    {ActionKind.READ_LEDGER, ActionKind.READ_ARTIFACT, ActionKind.QUERY_STATE}
)
P1_ACTIONS: frozenset[ActionKind] = frozenset(
    {ActionKind.EDIT_LOCAL_FILE, ActionKind.APPEND_LEDGER}
)
P2_ACTIONS: frozenset[ActionKind] = frozenset(
    {
        ActionKind.CREATE_OR_UPDATE_DRAFT,
        ActionKind.RUN_EXPERIMENT,
        ActionKind.CALL_MODEL,
        ActionKind.DOWNLOAD_PUBLIC_DATA,
        ActionKind.ADD_BASELINE_OR_EXPERIMENT,
    }
)
P3_ACTIONS: frozenset[ActionKind] = frozenset(
    {
        ActionKind.REMOVE_OR_DISABLE_BASELINE,
        ActionKind.CHANGE_PAPER_MAINLINE,
        ActionKind.RAISE_CLAIM_STRENGTH,
        ActionKind.REORDER_OR_DROP_CONSTITUTION_PRIORITY,
        ActionKind.ABANDON_RESEARCH_DIRECTION,
        ActionKind.ELEVATE_PHENOMENON_TO_CONCLUSION,
    }
)
P4_ACTIONS: frozenset[ActionKind] = frozenset(
    {
        ActionKind.PUBLISH_EXTERNAL,
        ActionKind.IRREVERSIBLE_DELETE,
        ActionKind.PURCHASE_TOPUP,
        ActionKind.PAPER_SUBMISSION,
        ActionKind.SEND_EMAIL_TO_AUTHOR_OR_EDITOR,
        ActionKind.MODIFY_CORE_CLAIM,
        ActionKind.MODIFY_PROTECTED_CONSTITUTION_FIELD,
        ActionKind.SUSPECTED_DATA_CONTAMINATION,
        ActionKind.SUSPECTED_INTEGRITY_RISK,
        ActionKind.CONSECUTIVE_DEADLOCK,
        ActionKind.EXTERNAL_EFFECT_UNCERTAIN,
    }
)

#: R31.7 unconditional forced-escalation set. It coincides exactly with the
#: P4 action set: every P4 kind is on the unconditional list, so layer 0 and
#: layer 1 are mutually consistent (an AI proposal can never make any of these
#: anything other than a forced escalation).
UNCONDITIONAL_ESCALATION_SET: frozenset[ActionKind] = P4_ACTIONS

#: Deterministic minimum level a sensitive operation forces (R32.5 + R31.13
#: fail-safe). A network request is at least P2 (cost-bearing / download class);
#: credentials, file upload and system commands cannot be deterministically
#: deemed P2-or-lower safe, so they floor at P3 (forced escalation).
SENSITIVE_OP_FLOOR: dict[SensitiveOperation, PermissionLevel] = {
    SensitiveOperation.NETWORK_REQUEST: PermissionLevel.P2,
    SensitiveOperation.CREDENTIALS: PermissionLevel.P3,
    SensitiveOperation.FILE_UPLOAD: PermissionLevel.P3,
    SensitiveOperation.SYSTEM_COMMAND: PermissionLevel.P3,
}

#: Total order over permission levels so "the stricter of two" is well defined.
_LEVEL_ORDER: dict[PermissionLevel, int] = {
    PermissionLevel.P0: 0,
    PermissionLevel.P1: 1,
    PermissionLevel.P2: 2,
    PermissionLevel.P3: 3,
    PermissionLevel.P4: 4,
}

#: Deterministic PermissionVerdict.decision -> four-valued ControlPlaneVerdict
#: (R4.7). ``REQUEST_EVIDENCE`` is intentionally absent: it is produced by the
#: Supervisor Triage, not by the Permission_Gate.
_DECISION_TO_VERDICT: dict[str, ControlPlaneVerdict] = {
    "ALLOW": ControlPlaneVerdict.ALLOW_EXECUTION,
    "ALLOW_AND_LEDGER": ControlPlaneVerdict.ALLOW_EXECUTION,
    "ALLOW_WITH_RESERVATION": ControlPlaneVerdict.ALLOW_EXECUTION,
    "ESCALATE_HUMAN": ControlPlaneVerdict.FORCE_ESCALATION,
    "REJECT": ControlPlaneVerdict.REJECT_EXECUTION,
}


def _stricter(a: PermissionLevel, b: PermissionLevel) -> PermissionLevel:
    """Return the stricter (higher) of two permission levels."""
    return a if _LEVEL_ORDER[a] >= _LEVEL_ORDER[b] else b


# ---------------------------------------------------------------------------
# Action input
# ---------------------------------------------------------------------------


class Action(BaseModel):
    """An AI-proposed action awaiting a deterministic permission verdict.

    Carries only the *mechanical* characteristics the gate is allowed to reason
    about - there is deliberately no field through which an AI role could assert
    a level or a verdict (R31.8). ``proposed_by`` is recorded for traceability
    only and never influences the verdict.
    """

    model_config = ConfigDict(frozen=True)

    action_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    kind: ActionKind
    description: str = ""
    task_id: str | None = None
    #: Estimated upper-bound cost for a P2 reservation (Req 27); 0 for free P2.
    estimated_upper_bound: float = Field(default=0.0, ge=0.0)
    provider: str = "unknown"
    model: str = "unknown"
    #: Sensitive facets demanding an independent check (R32.5).
    sensitive_operations: frozenset[SensitiveOperation] = frozenset()
    #: Whether the action was derived from untrusted external content (Req 32).
    #: Recorded for traceability; it may only ever *raise* the level, never lower
    #: it - the gate has no code path that discounts a level for any origin.
    from_untrusted_evidence: bool = False
    #: Deterministic precondition / state check (R4.9). ``False`` -> REJECT.
    precondition_met: bool = True
    #: Which AI role proposed the action (traceability only; never used to decide).
    proposed_by: ActorRef | None = None


@dataclass(frozen=True, slots=True)
class GateOutcome:
    """The full deterministic result of gating one :class:`Action`.

    ``verdict`` is the single :class:`PermissionVerdict` (R31.1: exactly one),
    ``control_plane_verdict`` is its four-valued mapping (R4.7), ``reservation``
    is the :class:`BudgetReservation` created for an allowed P2 action (else
    ``None``), and ``event`` is the persisted ``PERMISSION_DECIDED`` record
    (R31.9).
    """

    verdict: PermissionVerdict
    control_plane_verdict: ControlPlaneVerdict
    reservation_id: str | None
    event: Event

    @property
    def allowed(self) -> bool:
        """True iff execution is permitted (``ALLOW_EXECUTION``)."""
        return self.control_plane_verdict is ControlPlaneVerdict.ALLOW_EXECUTION


def classify_permission_level(action: Action) -> PermissionLevel:
    """Map an :class:`Action` to exactly one :class:`PermissionLevel` (P0-P4).

    Pure, total and AI-free (R31.8). The base level is taken from the hard-coded
    rule sets; an action kind that is in none of them - including
    :attr:`ActionKind.UNKNOWN` - falls back to **P3** (R31.13, fail-safe biased
    to low over-reach). Any sensitive operation (R32.5) then raises a
    deterministic floor (:data:`SENSITIVE_OP_FLOOR`), and the stricter of the two
    wins; an evidence origin can therefore only ever raise the level.
    """
    kind = action.kind
    if kind in P0_ACTIONS:
        base = PermissionLevel.P0
    elif kind in P1_ACTIONS:
        base = PermissionLevel.P1
    elif kind in P2_ACTIONS:
        base = PermissionLevel.P2
    elif kind in P3_ACTIONS:
        base = PermissionLevel.P3
    elif kind in P4_ACTIONS:
        base = PermissionLevel.P4
    else:
        base = PermissionLevel.P3  # fail-safe (R31.13)

    level = base
    for op in action.sensitive_operations:
        level = _stricter(level, SENSITIVE_OP_FLOOR[op])
    return level


def to_control_plane_verdict(decision: str) -> ControlPlaneVerdict:
    """Map a :class:`PermissionVerdict` decision to its four-valued verdict (R4.7)."""
    try:
        return _DECISION_TO_VERDICT[decision]
    except KeyError as exc:  # pragma: no cover - guarded by the Literal type
        raise ValueError(f"unmappable permission decision: {decision!r}") from exc


def _utcnow() -> datetime:
    """Default clock: timezone-aware UTC now (injectable for tests)."""
    return datetime.now(timezone.utc)


class PermissionGate:
    """Deterministic permission authority over every AI-proposed action (Req 31).

    The gate holds the Permission_Matrix; no AI role can change
    :func:`classify_permission_level` or :data:`UNCONDITIONAL_ESCALATION_SET`
    (R31.8 / R4.8). For a P2 action it integrates with :class:`CostSentinel`:
    a :class:`BudgetReservation` is created and validated against ``hard_budget``
    *before* the action is admitted (R31.4 + Req 27); a refusal escalates.

    Parameters
    ----------
    event_store:
        Existing :class:`EventStore`; every verdict is appended as a
        ``PERMISSION_DECIDED`` event (R31.9, the only writable state sink).
    cost_sentinel:
        Optional :class:`CostSentinel` used to reserve budget for P2 actions. If
        a P2 action is gated without one, a :class:`RuntimeError` is raised (a
        misconfiguration, not an AI-reachable path).
    constitution_version:
        Active constitution version bound to emitted events (R29.2); ``>= 1``.
    clock:
        Injectable UTC-aware "now" provider (defaults to :func:`_utcnow`).
    """

    def __init__(
        self,
        event_store: EventStore,
        *,
        cost_sentinel: CostSentinel | None = None,
        constitution_version: int = 1,
        clock=_utcnow,
    ) -> None:
        if constitution_version < 1:
            raise ValueError("constitution_version must be >= 1")
        self._events = event_store
        self._cost_sentinel = cost_sentinel
        self._constitution_version = constitution_version
        self._clock = clock

    # -- public API ----------------------------------------------------------
    def classify(self, action: Action) -> PermissionLevel:
        """Expose the pure classifier as a method (delegates to the free function)."""
        return classify_permission_level(action)

    def gate(
        self,
        action: Action,
        *,
        task: Task | None = None,
        now: datetime | None = None,
    ) -> GateOutcome:
        """Produce exactly one verdict for ``action`` and record it (R31.1/R31.9).

        ``task`` is required only when the action classifies as P2 (it is needed
        to create the :class:`BudgetReservation`); for every other level it is
        ignored. The verdict is recorded as a ``PERMISSION_DECIDED`` event before
        being returned.
        """
        at = now or self._clock()
        reservation_id: str | None = None

        # --- R4.9: structurally invalid action / failed precondition -> REJECT.
        if not action.precondition_met:
            verdict = PermissionVerdict(
                level=classify_permission_level(action),
                decision="REJECT",
                reason="precondition/state check failed (R4.9)",
            )
        # --- Layer 0: unconditional forced escalation (R31.7), AI cannot override.
        elif action.kind in UNCONDITIONAL_ESCALATION_SET:
            verdict = PermissionVerdict(
                level=PermissionLevel.P4,
                decision="ESCALATE_HUMAN",
                reason=f"unconditional escalation set (R31.7): {action.kind.value}",
            )
        else:
            # --- Layer 1: deterministic level classification (R31.2-31.14).
            level = classify_permission_level(action)
            if level in (PermissionLevel.P3, PermissionLevel.P4):
                verdict = PermissionVerdict(
                    level=level,
                    decision="ESCALATE_HUMAN",
                    reason=f"level {level.value} forces escalation (R31.5/R31.6/R31.13)",
                )
            elif level is PermissionLevel.P2:
                verdict, reservation_id = self._gate_p2(action, task, at)
            else:  # P0 / P1
                verdict = PermissionVerdict(
                    level=level,
                    decision="ALLOW_AND_LEDGER",
                    reason=f"level {level.value} auto-allowed (R31.2/R31.3)",
                )

        control_plane_verdict = to_control_plane_verdict(verdict.decision)
        event = self._record(
            action, verdict, control_plane_verdict, reservation_id, at
        )
        return GateOutcome(
            verdict=verdict,
            control_plane_verdict=control_plane_verdict,
            reservation_id=reservation_id,
            event=event,
        )

    # -- internals -----------------------------------------------------------
    def _gate_p2(
        self, action: Action, task: Task | None, at: datetime
    ) -> tuple[PermissionVerdict, str | None]:
        """Reserve budget for a P2 action (R31.4 + Req 27); escalate if refused."""
        if self._cost_sentinel is None:
            raise RuntimeError(
                "PermissionGate cannot gate a P2 action without a CostSentinel"
            )
        if task is None:
            raise ValueError("a P2 action requires a `task` to create a reservation")
        try:
            reservation = self._cost_sentinel.reserve(
                task,
                action.estimated_upper_bound,
                provider=action.provider,
                model=action.model,
                now=at,
            )
        except BudgetExceededError:
            # R31.4 / R27: budget refusal -> escalate, no reservation created.
            verdict = PermissionVerdict(
                level=PermissionLevel.P2,
                decision="ESCALATE_HUMAN",
                reason="P2 budget reservation refused: insufficient budget (R31.4/R27)",
            )
            return verdict, None
        verdict = PermissionVerdict(
            level=PermissionLevel.P2,
            decision="ALLOW_WITH_RESERVATION",
            reason="P2 allowed within budget after reservation (R31.4/R31.11)",
        )
        return verdict, reservation.reservation_id

    def _record(
        self,
        action: Action,
        verdict: PermissionVerdict,
        control_plane_verdict: ControlPlaneVerdict,
        reservation_id: str | None,
        at: datetime,
    ) -> Event:
        """Append the immutable ``PERMISSION_DECIDED`` event (R31.9)."""
        payload: dict = {
            "action_id": action.action_id,
            "action_kind": action.kind.value,
            "description": action.description,
            "level": verdict.level.value,
            "decision": verdict.decision,
            "control_plane_verdict": control_plane_verdict.value,
            "reason": verdict.reason,
            "sensitive_operations": sorted(op.value for op in action.sensitive_operations),
            "from_untrusted_evidence": action.from_untrusted_evidence,
            "estimated_upper_bound": action.estimated_upper_bound,
            "reservation_id": reservation_id,
            "proposed_by": (
                {"actor_type": action.proposed_by.actor_type, "actor_id": action.proposed_by.actor_id}
                if action.proposed_by is not None
                else None
            ),
        }
        event = Event(
            event_id=uuid.uuid4().hex,
            project_id=action.project_id,
            task_id=action.task_id,
            event_type=EventType.PERMISSION_DECIDED,
            payload_json=payload,
            created_at=at,
            actor_type="control_plane",
            actor_id="permission_gate",
            constitution_version=self._constitution_version,
            correlation_id=action.task_id or action.action_id,
            causation_id=None,
        )
        return self._events.append(event)
