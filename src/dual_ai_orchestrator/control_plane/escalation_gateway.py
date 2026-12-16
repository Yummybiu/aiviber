"""Escalation Gateway - Incident_Package construction (spec task 8.1).

This module is **pure deterministic control-plane logic**: it performs no AI
call, imports no Provider SDK and makes no semantic judgement. Given an
:class:`EscalationContext` describing why an escalation is being raised, it
builds the fixed-field :class:`~dual_ai_orchestrator.common.models.IncidentPackage`
mandated by Requirement 16.1, attaches the four one-click options (Req 16.2 /
R25.4) and records the escalation to the unified event stream as an
``INCIDENT_CREATED`` event so it projects into the read-only ``incident_ledger``
view (R16.5 / Req 33).

Scope of task 8.1 (this module):

* :func:`build_incident_package` - assemble the fixed-field Incident_Package,
  explicitly carrying ``irreversible_occurred`` (R16.6) and
  ``provider_side_uncertainty`` (R26.9, the honest provider-side latent
  side-effect / delayed-billing boundary).
* The four one-click options, selectable per scenario (R16.2 default set
  ``Resume / Use backup model / Pause / Open logs``; R25.4 MVP set
  ``RESUME / USE_BACKUP_MODEL / PAUSE / ABORT_TASK``).
* :meth:`EscalationGateway.create_incident` - build the package and append the
  ``INCIDENT_CREATED`` event (projected to ``incident_ledger``), reusing the
  append-only :class:`~dual_ai_orchestrator.persistence.event_store.EventStore`.

Scope of task 8.3 (this module, the unified escalation trigger path + dedup):

* :class:`EscalationCategory` - the nine-value escalation category enum (R8.9).
* :meth:`EscalationGateway.derive_escalation_key` - the deterministic
  four-segment de-duplication key
  ``hash(project_id + task_id + escalation_category + cause_signature)`` (R8.9).
  ``cause_signature`` is supplied by the caller and must be stable across
  retries of the same root cause (it excludes ``attempt_id`` / retry count /
  timestamps / transient error text).
* :meth:`EscalationGateway.escalate_deduplicated` - the single funnel every
  escalation trigger passes through. It derives the ``escalation_key``, and
  **at most one unresolved Incident may exist per key** (R16.7 / R18.6): the
  first trigger creates exactly one Incident (one ``INCIDENT_CREATED`` event)
  and moves the task to ``PAUSED_NEEDS_HUMAN`` / ``PAUSED_AMBIGUOUS_OUTCOME``
  via the fault state machine; repeat triggers while the Incident is unresolved
  are *attached* to it (an ``INCIDENT_DUPLICATE_SUPPRESSED`` event incrementing
  the duplicate count) instead of creating a new Incident. Only after the
  existing Incident emits ``INCIDENT_RESOLVED`` (:meth:`resolve_incident`) may a
  new Incident be created for the same key.
* :meth:`EscalationGateway.notify_human` - surfaces the four one-click options
  of an Incident_Package (R16.2 / R25.4).
* :class:`GatewayEscalationHook` - an :class:`EscalationHook`-compatible adapter
  so the recovery strategy / cost sentinel / outbox reconciler can route their
  escalations through this single deduplicating gateway.

The task state transition reuses the deterministic fault state machine
(:mod:`dual_ai_orchestrator.control_plane.fault_state_machine`); this module
performs no AI call and imports no Provider SDK.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable

from dual_ai_orchestrator.common.models import (
    CheckpointRef,
    Event,
    EventType,
    IncidentPackage,
    TaskState,
)
from dual_ai_orchestrator.control_plane.fault_state_machine import (
    LEGAL_TRANSITIONS,
    FsmEvent,
    try_transition,
)
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.persistence.ledger_projection import (
    LedgerProjection,
    LedgerType,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import sqlite3

__all__ = [
    "IncidentOptionSet",
    "DEFAULT_INCIDENT_OPTIONS",
    "MVP_INCIDENT_OPTIONS",
    "INCIDENT_OPTIONS_BY_SET",
    "EscalationCategory",
    "ESCALATION_TARGET_STATE",
    "EscalationContext",
    "EscalationOutcome",
    "build_incident_package",
    "build_incident_event",
    "compute_escalation_key",
    "EscalationGateway",
    "GatewayEscalationHook",
]


class IncidentOptionSet(str, Enum):
    """Which set of four one-click options an Incident_Package offers.

    * :attr:`DEFAULT` - the general escalation options of R16.2.
    * :attr:`MVP` - the MVP-scenario options of R25.4.
    """

    DEFAULT = "default"
    MVP = "mvp"


#: R16.2 default one-click options.
DEFAULT_INCIDENT_OPTIONS: tuple[str, ...] = (
    "Resume",
    "Use backup model",
    "Pause",
    "Open logs",
)

#: R25.4 MVP-scenario one-click options.
MVP_INCIDENT_OPTIONS: tuple[str, ...] = (
    "RESUME",
    "USE_BACKUP_MODEL",
    "PAUSE",
    "ABORT_TASK",
)

#: Deterministic mapping from option-set selector to the exact four options.
INCIDENT_OPTIONS_BY_SET: dict[IncidentOptionSet, tuple[str, ...]] = {
    IncidentOptionSet.DEFAULT: DEFAULT_INCIDENT_OPTIONS,
    IncidentOptionSet.MVP: MVP_INCIDENT_OPTIONS,
}


class EscalationCategory(str, Enum):
    """R8.9 nine-value escalation category (one of the four key segments).

    Each value names *why* an escalation is raised; together with
    ``project_id`` / ``task_id`` / ``cause_signature`` it derives the
    ``escalation_key`` used for de-duplication.
    """

    OPERATIONAL_FAULT = "OPERATIONAL_FAULT"  # L3 non-recoverable runtime fault
    AMBIGUOUS_OUTCOME = "AMBIGUOUS_OUTCOME"  # Req 26 ambiguous irreversible effect
    EPISTEMIC_DEADLOCK = "EPISTEMIC_DEADLOCK"  # Req 18 deadlock break failed
    PERMISSION_P3_DIRECTION = "PERMISSION_P3_DIRECTION"  # R31.5 P3 direction change
    PERMISSION_P4_IRREVERSIBLE = "PERMISSION_P4_IRREVERSIBLE"  # R31.6 irreversible/outward
    CONSTITUTION_PROTECTED_CHANGE = "CONSTITUTION_PROTECTED_CHANGE"  # Req 29 protected field
    CLAIM_INTEGRITY = "CLAIM_INTEGRITY"  # academic-integrity / contamination risk
    BUDGET_HARD_STOP = "BUDGET_HARD_STOP"  # Req 27 budget 100% hard_stop
    NONCONVERGENCE = "NONCONVERGENCE"  # Executor/Supervisor two-round non-convergence


#: R8.8 deterministic mapping from escalation category to the paused TaskState
#: the relevant task must enter. ``AMBIGUOUS_OUTCOME`` pauses into
#: ``PAUSED_AMBIGUOUS_OUTCOME`` (R11.9 / R26.6); every other category pauses
#: into ``PAUSED_NEEDS_HUMAN``.
ESCALATION_TARGET_STATE: dict[EscalationCategory, TaskState] = {
    EscalationCategory.OPERATIONAL_FAULT: TaskState.PAUSED_NEEDS_HUMAN,
    EscalationCategory.AMBIGUOUS_OUTCOME: TaskState.PAUSED_AMBIGUOUS_OUTCOME,
    EscalationCategory.EPISTEMIC_DEADLOCK: TaskState.PAUSED_NEEDS_HUMAN,
    EscalationCategory.PERMISSION_P3_DIRECTION: TaskState.PAUSED_NEEDS_HUMAN,
    EscalationCategory.PERMISSION_P4_IRREVERSIBLE: TaskState.PAUSED_NEEDS_HUMAN,
    EscalationCategory.CONSTITUTION_PROTECTED_CHANGE: TaskState.PAUSED_NEEDS_HUMAN,
    EscalationCategory.CLAIM_INTEGRITY: TaskState.PAUSED_NEEDS_HUMAN,
    EscalationCategory.BUDGET_HARD_STOP: TaskState.PAUSED_NEEDS_HUMAN,
    EscalationCategory.NONCONVERGENCE: TaskState.PAUSED_NEEDS_HUMAN,
}


def compute_escalation_key(
    project_id: str,
    task_id: str,
    escalation_category: EscalationCategory | str,
    cause_signature: str,
) -> str:
    """Derive the four-segment de-duplication key (R8.9, deterministic).

    ``escalation_key = hash(project_id + task_id + escalation_category +
    cause_signature)``. The four segments are joined with a non-printable unit
    separator (``\\x1f``) so distinct segment tuples can never collide by
    concatenation, then hashed with SHA-256. The result is stable across
    process runs and across retries of the same root cause (because
    ``cause_signature`` is required to exclude ``attempt_id`` / retry count /
    timestamps / transient error text - see R8.9).
    """
    category = (
        escalation_category.value
        if isinstance(escalation_category, EscalationCategory)
        else str(escalation_category)
    )
    raw = "\x1f".join((project_id, task_id, category, cause_signature))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EscalationContext:
    """Deterministic input describing why an escalation is being raised.

    Carries exactly the information needed to populate the fixed-field
    Incident_Package (R16.1) plus the provenance needed to record the
    ``INCIDENT_CREATED`` event. The two ``escalation_*`` fields are present for
    the task 8.3 de-duplication boundary and are unused by task 8.1.

    Attributes
    ----------
    project_id / task_id:
        Identify the project and current task the incident concerns.
    failure_category:
        Short category label for the failure (e.g. ``"balance_exhausted"``).
    what_happened / what_completed:
        Human-readable narrative of the failure and of work already completed.
    irreversible_occurred:
        R16.6 - whether an irreversible operation occurred during the fault.
        Recorded verbatim and never inferred away.
    provider_side_uncertainty:
        R26.9 - honest declaration that the system cannot guarantee the
        provider produced no delayed side-effect / delayed bill.
    system_status / suggested_human_action:
        Current system status and the suggested human action.
    safe_resume_point:
        The :class:`CheckpointRef` to resume from (R16.1 / R16.3).
    option_set:
        Which one-click option set to offer (default vs MVP).
    constitution_version / correlation_id / causation_id / actor_id:
        Event-stream provenance fields. ``correlation_id`` defaults to a stable
        value derived from project/task when omitted.
    escalation_category / cause_signature:
        Task 8.3 de-duplication inputs (four-segment ``escalation_key``); unused
        by task 8.1 but accepted so callers can pass them through unchanged.
    """

    project_id: str
    task_id: str
    failure_category: str
    what_happened: str
    what_completed: str
    irreversible_occurred: bool
    system_status: str
    suggested_human_action: str
    safe_resume_point: CheckpointRef
    provider_side_uncertainty: bool = False
    option_set: IncidentOptionSet = IncidentOptionSet.DEFAULT
    constitution_version: int = 1
    correlation_id: str | None = None
    causation_id: str | None = None
    actor_id: str = "escalation_gateway"
    # --- task 8.3 de-duplication inputs (four-segment escalation_key) -------
    escalation_category: EscalationCategory | None = None
    cause_signature: str | None = None
    # Current task state, used to drive the fault-state-machine transition into
    # the paused state when the escalation creates a new Incident (R8.8).
    current_task_state: TaskState = TaskState.RUNNING

    def effective_correlation_id(self) -> str:
        """Return the correlation id, falling back to a stable derived value."""
        if self.correlation_id:
            return self.correlation_id
        return f"escalation:{self.project_id}:{self.task_id}"

    def require_dedup_inputs(self) -> tuple[EscalationCategory, str]:
        """Return ``(escalation_category, cause_signature)`` or raise.

        The unified escalation path (task 8.3) requires both four-segment-key
        inputs. They are optional on the dataclass only so the task-8.1
        Incident_Package build path can be exercised without them.
        """
        if self.escalation_category is None:
            raise ValueError(
                "escalation_category is required to derive an escalation_key "
                "(R8.9): set it to one of the nine EscalationCategory values"
            )
        if not self.cause_signature:
            raise ValueError(
                "cause_signature is required to derive an escalation_key (R8.9) "
                "and must be stable across retries of the same root cause"
            )
        return self.escalation_category, self.cause_signature


def build_incident_package(
    ctx: EscalationContext, *, incident_id: str | None = None
) -> IncidentPackage:
    """Assemble the fixed-field Incident_Package for ``ctx`` (R16.1 / R16.2).

    The package carries every field mandated by R16.1, explicitly surfaces
    ``irreversible_occurred`` (R16.6) and ``provider_side_uncertainty`` (R26.9),
    and offers the four one-click options selected by ``ctx.option_set``
    (R16.2 default / R25.4 MVP). This is a pure function: it allocates an
    ``incident_id`` (when not supplied) but performs no I/O.
    """
    return IncidentPackage(
        incident_id=incident_id or uuid.uuid4().hex,
        project=ctx.project_id,
        current_task=ctx.task_id,
        failure_category=ctx.failure_category,
        what_happened=ctx.what_happened,
        what_completed=ctx.what_completed,
        irreversible_occurred=ctx.irreversible_occurred,
        provider_side_uncertainty=ctx.provider_side_uncertainty,
        system_status=ctx.system_status,
        suggested_human_action=ctx.suggested_human_action,
        safe_resume_point=ctx.safe_resume_point,
        options=list(INCIDENT_OPTIONS_BY_SET[ctx.option_set]),
    )


def build_incident_event(
    pkg: IncidentPackage,
    ctx: EscalationContext,
    *,
    event_id: str | None = None,
    created_at: datetime | None = None,
    escalation_key: str | None = None,
    target_state: TaskState | None = None,
) -> Event:
    """Build the immutable ``INCIDENT_CREATED`` Event recording ``pkg`` (R16.5).

    The payload carries the full Incident_Package (so the read-only
    ``incident_ledger`` projection faithfully reflects what the human was sent)
    plus the option-set selector. When the escalation went through the
    deduplicating path (task 8.3) the ``escalation_key`` and the paused
    ``target_state`` are also recorded so later triggers can find this Incident
    by key and so the projection reflects the task state it drove. ``actor_type``
    is fixed to ``"control_plane"`` because building/recording an incident is a
    deterministic control-plane act with no AI involvement.
    """
    payload: dict = {
        "incident_id": pkg.incident_id,
        "incident_package": pkg.model_dump(mode="json"),
        "option_set": ctx.option_set.value,
    }
    if escalation_key is not None:
        payload["escalation_key"] = escalation_key
    if target_state is not None:
        payload["target_state"] = target_state.value
    return Event(
        event_id=event_id or uuid.uuid4().hex,
        project_id=ctx.project_id,
        task_id=ctx.task_id,
        event_type=EventType.INCIDENT_CREATED,
        payload_json=payload,
        created_at=created_at or datetime.now(timezone.utc),
        actor_type="control_plane",
        actor_id=ctx.actor_id,
        constitution_version=ctx.constitution_version,
        correlation_id=ctx.effective_correlation_id(),
        causation_id=ctx.causation_id,
    )


@dataclass(frozen=True, slots=True)
class EscalationOutcome:
    """Result of a single deduplicated escalation trigger (task 8.3).

    Attributes
    ----------
    escalation_key:
        The four-segment de-duplication key the trigger derived (R8.9).
    incident_package:
        The Incident_Package the human sees - freshly built for a new Incident,
        or the *existing* unresolved Incident's package when this trigger was a
        duplicate.
    incident_id:
        Id of the Incident this trigger maps to (new or pre-existing).
    is_new:
        ``True`` when this trigger created a brand-new Incident; ``False`` when
        it was attached to an already-open Incident for the same key (R16.7).
    duplicate_count:
        Number of duplicate triggers attached to this Incident so far - ``0``
        for a brand-new Incident, ``>= 1`` for each suppressed repeat.
    target_state:
        The paused TaskState the relevant task is in / was moved to (R8.8).
    transition_applied:
        ``True`` when a legal fault-state-machine edge moved the task from
        ``ctx.current_task_state`` into ``target_state`` for a new Incident.
    event:
        The persisted event: an ``INCIDENT_CREATED`` for a new Incident, or an
        ``INCIDENT_DUPLICATE_SUPPRESSED`` for a duplicate.
    """

    escalation_key: str
    incident_package: IncidentPackage
    incident_id: str
    is_new: bool
    duplicate_count: int
    target_state: TaskState
    transition_applied: bool
    event: Event


def _pause_event_for(
    current_state: TaskState, target_state: TaskState
) -> FsmEvent | None:
    """Return the legal fault-state-machine event from ``current`` to ``target``.

    Reuses the single source of truth in
    :data:`~dual_ai_orchestrator.control_plane.fault_state_machine.LEGAL_TRANSITIONS`
    rather than re-deriving the edge set. Returns ``None`` when no direct legal
    edge exists (e.g. the task is already in the target paused state).
    """
    for (frm, event), to in LEGAL_TRANSITIONS.items():
        if frm == current_state and to == target_state:
            return event
    return None


class EscalationGateway:
    """Builds Incident_Packages, records them and deduplicates escalations (Req 16/8/18).

    Deterministic control-plane component over the append-only
    :class:`~dual_ai_orchestrator.persistence.event_store.EventStore` and the
    read-only :class:`~dual_ai_orchestrator.persistence.ledger_projection.LedgerProjection`.

    * Task 8.1: :meth:`build_incident_package` / :meth:`create_incident`.
    * Task 8.3: :meth:`derive_escalation_key` / :meth:`escalate_deduplicated`
      (the single funnel for every escalation trigger, with at-most-one
      unresolved Incident per ``escalation_key``) / :meth:`resolve_incident` /
      :meth:`notify_human`.

    Performs no AI call and imports no Provider SDK.
    """

    def __init__(
        self,
        event_store: EventStore,
        *,
        ledger: LedgerProjection | None = None,
    ) -> None:
        self.event_store = event_store
        if ledger is not None:
            self._ledger = ledger
        else:
            # Both wrap the same connection; reuse the EventStore's so reads and
            # writes see one consistent event stream.
            self._ledger = LedgerProjection(event_store._conn)  # noqa: SLF001

    # -- task 8.1: build + record -------------------------------------------
    def build_incident_package(
        self, ctx: EscalationContext, *, incident_id: str | None = None
    ) -> IncidentPackage:
        """R16.1 fixed fields; R16.6 irreversible flag; R26.9 provider-side boundary."""
        return build_incident_package(ctx, incident_id=incident_id)

    def create_incident(
        self,
        ctx: EscalationContext,
        *,
        incident_id: str | None = None,
        event_id: str | None = None,
        created_at: datetime | None = None,
        escalation_key: str | None = None,
        target_state: TaskState | None = None,
    ) -> tuple[IncidentPackage, Event]:
        """Build the Incident_Package and append its ``INCIDENT_CREATED`` event.

        Returns the package together with the persisted event. The event
        projects into the read-only ``incident_ledger`` (R16.5 / Req 33). On a
        write failure the EventStore raises and no partial state survives
        (R33.7); the package is still returned to the caller only on success.
        """
        pkg = build_incident_package(ctx, incident_id=incident_id)
        event = build_incident_event(
            pkg,
            ctx,
            event_id=event_id,
            created_at=created_at,
            escalation_key=escalation_key,
            target_state=target_state,
        )
        persisted = self.event_store.append(event)
        return pkg, persisted

    # -- task 8.3: escalation_key derivation --------------------------------
    def derive_escalation_key(self, ctx: EscalationContext) -> str:
        """R8.9 four-segment de-duplication key.

        ``hash(project_id + task_id + escalation_category + cause_signature)``.
        Requires ``ctx.escalation_category`` and ``ctx.cause_signature`` to be
        set (raises :class:`ValueError` otherwise).
        """
        category, cause_signature = ctx.require_dedup_inputs()
        return compute_escalation_key(
            ctx.project_id, ctx.task_id, category, cause_signature
        )

    # -- task 8.3: unified deduplicating escalation funnel ------------------
    def escalate_deduplicated(
        self,
        ctx: EscalationContext,
        *,
        incident_id: str | None = None,
        event_id: str | None = None,
        created_at: datetime | None = None,
    ) -> EscalationOutcome:
        """Route one escalation trigger through the dedup funnel (R8.8/R16.7/R18.6).

        Derives the ``escalation_key``; if an unresolved Incident already exists
        for that key, the trigger is *attached* to it - an
        ``INCIDENT_DUPLICATE_SUPPRESSED`` event is appended (incrementing the
        duplicate count) and the existing Incident_Package is returned, **no new
        Incident is created**. Otherwise exactly one new Incident is created
        (one ``INCIDENT_CREATED`` event) and the relevant task is moved into its
        paused state (``PAUSED_NEEDS_HUMAN`` / ``PAUSED_AMBIGUOUS_OUTCOME``) via
        the fault state machine.

        Note: returns a richer :class:`EscalationOutcome` (rather than the bare
        ``IncidentPackage`` sketched in design.md) so callers can tell a new
        Incident from a suppressed duplicate and read the dedup bookkeeping; the
        package is available on ``outcome.incident_package``.
        """
        category, _ = ctx.require_dedup_inputs()
        escalation_key = self.derive_escalation_key(ctx)
        target_state = ESCALATION_TARGET_STATE[category]

        existing = self._find_unresolved_incident(ctx, escalation_key)
        if existing is not None:
            return self._attach_duplicate(
                ctx,
                escalation_key,
                existing,
                target_state,
                created_at=created_at,
                event_id=event_id,
            )

        return self._create_new_incident(
            ctx,
            escalation_key,
            target_state,
            incident_id=incident_id,
            event_id=event_id,
            created_at=created_at,
        )

    def resolve_incident(
        self,
        incident_id: str,
        *,
        resolution: str = "",
        actor_type: str = "human",
        actor_id: str = "human",
        event_id: str | None = None,
        created_at: datetime | None = None,
    ) -> Event:
        """Emit ``INCIDENT_RESOLVED`` for ``incident_id`` (R16.7 / Req 33).

        After this, the same ``escalation_key`` may create a new Incident again.
        Provenance (project/task/escalation_key/correlation/constitution) is
        inherited from the Incident's ``INCIDENT_CREATED`` event so the
        resolution stays on the same audit chain. Raises :class:`LookupError`
        when the Incident does not exist.
        """
        created = self._find_incident_created(incident_id)
        if created is None:
            raise LookupError(f"incident not found: {incident_id!r}")

        payload = {
            "incident_id": incident_id,
            "escalation_key": created.payload.get("escalation_key"),
            "resolution": resolution,
        }
        event = Event(
            event_id=event_id or uuid.uuid4().hex,
            project_id=created.project_id,
            task_id=created.task_id,
            event_type=EventType.INCIDENT_RESOLVED,
            payload_json=payload,
            created_at=created_at or datetime.now(timezone.utc),
            actor_type=actor_type,  # type: ignore[arg-type]
            actor_id=actor_id,
            constitution_version=created.constitution_version,
            correlation_id=created.correlation_id,
            causation_id=created.event_id,
        )
        return self.event_store.append(event)

    def notify_human(self, pkg: IncidentPackage) -> list[str]:
        """Surface the four one-click options for ``pkg`` (R16.2 / R25.4).

        The Incident itself is already recorded to the event stream (and thus
        the ``incident_ledger``) by :meth:`create_incident` /
        :meth:`escalate_deduplicated`; actual delivery to a UI is the entry
        point's job. This returns the exact four options the human may pick.
        """
        return list(pkg.options)

    # -- internals: new vs duplicate ----------------------------------------
    def _create_new_incident(
        self,
        ctx: EscalationContext,
        escalation_key: str,
        target_state: TaskState,
        *,
        incident_id: str | None,
        event_id: str | None,
        created_at: datetime | None,
    ) -> EscalationOutcome:
        # Reuse the fault state machine to move the task into its paused state.
        event = _pause_event_for(ctx.current_task_state, target_state)
        transition_applied = False
        if event is not None:
            result = try_transition(ctx.current_task_state, event)
            transition_applied = result.accepted

        pkg, created_event = self.create_incident(
            ctx,
            incident_id=incident_id,
            event_id=event_id,
            created_at=created_at,
            escalation_key=escalation_key,
            target_state=target_state,
        )
        return EscalationOutcome(
            escalation_key=escalation_key,
            incident_package=pkg,
            incident_id=pkg.incident_id,
            is_new=True,
            duplicate_count=0,
            target_state=target_state,
            transition_applied=transition_applied,
            event=created_event,
        )

    def _attach_duplicate(
        self,
        ctx: EscalationContext,
        escalation_key: str,
        existing: "_UnresolvedIncident",
        target_state: TaskState,
        *,
        created_at: datetime | None,
        event_id: str | None,
    ) -> EscalationOutcome:
        duplicate_count = existing.duplicate_count + 1
        payload = {
            "incident_id": existing.incident_id,
            "escalation_key": escalation_key,
            "duplicate_count": duplicate_count,
            "repeat_failure_category": ctx.failure_category,
        }
        dup_event = Event(
            event_id=event_id or uuid.uuid4().hex,
            project_id=ctx.project_id,
            task_id=ctx.task_id,
            event_type=EventType.INCIDENT_DUPLICATE_SUPPRESSED,
            payload_json=payload,
            created_at=created_at or datetime.now(timezone.utc),
            actor_type="control_plane",
            actor_id=ctx.actor_id,
            constitution_version=ctx.constitution_version,
            correlation_id=ctx.effective_correlation_id(),
            causation_id=existing.created_event_id,
        )
        persisted = self.event_store.append(dup_event)
        return EscalationOutcome(
            escalation_key=escalation_key,
            incident_package=existing.package,
            incident_id=existing.incident_id,
            is_new=False,
            duplicate_count=duplicate_count,
            target_state=existing.target_state or target_state,
            transition_applied=False,
            event=persisted,
        )

    # -- internals: incident-ledger reads -----------------------------------
    def _find_unresolved_incident(
        self, ctx: EscalationContext, escalation_key: str
    ) -> "_UnresolvedIncident | None":
        """Find the open Incident for ``escalation_key`` on this task, if any.

        Reads the Incident_Ledger projection (scoped to project/task), tracks
        which Incidents have been resolved and how many duplicates each has
        accrued, and returns the single unresolved Incident matching the key
        (R16.7 guarantees at most one). Returns ``None`` when none is open.
        """
        entries = self._ledger.project(
            LedgerType.INCIDENT,
            project_id=ctx.project_id,
            task_id=ctx.task_id,
        )
        created: dict[str, LedgerEntryLike] = {}
        resolved: set[str] = set()
        duplicate_counts: dict[str, int] = {}
        for entry in entries:
            incident_id = entry.payload.get("incident_id")
            if not isinstance(incident_id, str):
                continue
            if entry.event_type == EventType.INCIDENT_CREATED:
                if entry.payload.get("escalation_key") == escalation_key:
                    created[incident_id] = entry
            elif entry.event_type == EventType.INCIDENT_RESOLVED:
                resolved.add(incident_id)
            elif entry.event_type == EventType.INCIDENT_DUPLICATE_SUPPRESSED:
                duplicate_counts[incident_id] = (
                    duplicate_counts.get(incident_id, 0) + 1
                )

        open_entries = [
            entry
            for incident_id, entry in created.items()
            if incident_id not in resolved
        ]
        if not open_entries:
            return None
        # Invariant R16.7: at most one. If more than one ever appears, pick the
        # most recently created so repeats attach to the latest open Incident.
        chosen = max(open_entries, key=lambda e: (e.created_at, e.event_id))
        incident_id = chosen.payload["incident_id"]
        package_payload = chosen.payload.get("incident_package")
        package = IncidentPackage.model_validate(package_payload)
        target_raw = chosen.payload.get("target_state")
        target_state = TaskState(target_raw) if target_raw is not None else None
        return _UnresolvedIncident(
            incident_id=incident_id,
            created_event_id=chosen.event_id,
            package=package,
            duplicate_count=duplicate_counts.get(incident_id, 0),
            target_state=target_state,
        )

    def _find_incident_created(self, incident_id: str):
        """Return the INCIDENT_CREATED ledger entry for ``incident_id`` or None."""
        for entry in self._ledger.project(LedgerType.INCIDENT):
            if (
                entry.event_type == EventType.INCIDENT_CREATED
                and entry.payload.get("incident_id") == incident_id
            ):
                return entry
        return None


@dataclass(frozen=True, slots=True)
class _UnresolvedIncident:
    """Snapshot of an open Incident found in the ledger (internal)."""

    incident_id: str
    created_event_id: str
    package: IncidentPackage
    duplicate_count: int
    target_state: TaskState | None


# A structural alias for the ledger entry shape this module reads. Kept as a
# bare name in annotations to avoid importing the concrete LedgerEntry type at
# runtime; the projection returns dataclass instances with these attributes.
if TYPE_CHECKING:  # pragma: no cover - typing only
    from dual_ai_orchestrator.persistence.ledger_projection import (
        LedgerEntry as LedgerEntryLike,
    )
else:  # pragma: no cover - runtime placeholder
    LedgerEntryLike = Any


@dataclass
class GatewayEscalationHook:
    """:class:`EscalationHook`-compatible adapter onto the deduplicating gateway.

    Lets the recovery strategy (task 4.5), the cost sentinel (task 6.3) and the
    outbox reconciler (task 3.6) route their escalations through the single
    :class:`EscalationGateway` funnel without depending on its concrete types.
    ``context_factory`` maps a caller-specific request plus a reason string into
    a fully-populated :class:`EscalationContext` (including its
    ``escalation_category`` and ``cause_signature``); the hook then funnels it
    through :meth:`EscalationGateway.escalate_deduplicated` and returns the
    Incident id as the opaque escalation reference.
    """

    gateway: EscalationGateway
    context_factory: Callable[[Any, str], EscalationContext]
    outcomes: list[EscalationOutcome] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.outcomes is None:
            self.outcomes = []

    def __call__(self, request: Any, reason: str) -> str:
        ctx = self.context_factory(request, reason)
        outcome = self.gateway.escalate_deduplicated(ctx)
        self.outcomes.append(outcome)
        return outcome.incident_id
