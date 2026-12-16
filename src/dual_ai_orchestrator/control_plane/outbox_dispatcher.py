"""Non_Idempotent_External_Effect three-phase outbox + Ambiguous_Outcome
handling (spec task 3.6, Req 26).

This module is the deterministic, **non-AI** control-plane core that drives the
third side-effect tier from design.md "子系统 2：三层副作用安全语义与防重放" and
"决策 2"（三段式 outbox）: ``Non_Idempotent_External_Effect`` →
**Intent → Dispatch → Reconcile**.

The outbox state flow (design mermaid) and the requirement each edge satisfies::

    [*]        --record intent (persist outbox row, same tx)-->  INTENT      (R26.4)
    INTENT     --dispatch the external action-->                 DISPATCHED  (R26.4) -> OUTBOX_DISPATCHED
    DISPATCHED --reconcile confirms it took effect-->            RECONCILED  (R26.5) -> OUTBOX_RECONCILED
    DISPATCHED --cannot prove executed/not executed-->           AMBIGUOUS   (R26.6)
    AMBIGUOUS  --Human / deterministic reconcile: executed-->    RECONCILED  (R26.8) -> OUTBOX_RECONCILED
    AMBIGUOUS  --Human: confirmed NOT executed-->                INTENT      (R26.8, re-dispatchable)
    INTENT     --intent cancelled (never dispatched)-->          RELEASED

Load-bearing core invariant (R26.7 / R15.6): **if the system cannot prove a
non-idempotent external side effect has *not* executed (Ambiguous_Outcome), it
NEVER auto-replays the side effect.** Instead the owning task is moved to
``PAUSED_AMBIGUOUS_OUTCOME`` (reusing the shared fault state machine), automatic
replay is forbidden, and the situation is force-escalated through an injected
escalation **interface boundary** - this module deliberately does *not*
re-implement the task-8 ``Escalation_Gateway``; it only depends on the small
:class:`OutboxEscalationHook` protocol. A task leaves ``PAUSED_AMBIGUOUS_OUTCOME``
only via :meth:`OutboxDispatcher.resolve_ambiguous` (Human adjudication or a
deterministic reconcile result), per R26.8.

Honest capability boundary (R26.9): when an outcome is ambiguous the system can
only guarantee it will not *actively* launch a new billable / external action;
it cannot guarantee the provider produced no delayed side effect / delayed bill.
That uncertainty is surfaced verbatim via ``provider_side_uncertainty`` on the
escalation context so the Incident_Package can declare it truthfully.

Persistence is **reused, not rebuilt**: this module writes only to the existing
``side_effect_outbox`` table and appends ``OUTBOX_DISPATCHED`` /
``OUTBOX_RECONCILED`` events through the existing
:class:`~dual_ai_orchestrator.persistence.event_store.EventStore` (the only
writable state sink, Req 33). It issues no DDL and never builds an
Incident_Package.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Protocol

from dual_ai_orchestrator.common.models import (
    CheckpointRef,
    Event,
    EventType,
    SideEffectClass,
    TaskState,
)
from dual_ai_orchestrator.control_plane.fault_state_machine import (
    FsmEvent,
    try_transition,
)
from dual_ai_orchestrator.persistence.event_store import EventStore

__all__ = [
    "OutboxPhase",
    "ReconcileVerdict",
    "OutboxError",
    "OutboxRecordNotFoundError",
    "IllegalOutboxPhaseError",
    "OutboxRecord",
    "AmbiguousContext",
    "OutboxEscalationHook",
    "RecordingOutboxEscalationHook",
    "IntentOutcome",
    "DispatchOutcome",
    "ReconcileOutcome",
    "OutboxDispatcher",
]

#: Injectable UTC-aware "now" provider (mirrors the rest of the control plane).
Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _dt_to_text(dt: datetime) -> str:
    return dt.isoformat(timespec="milliseconds")


class OutboxPhase(str, Enum):
    """The five persistable phases of a Non_Idempotent_External_Effect (R26.4+).

    Mirrors the ``phase`` column of the ``side_effect_outbox`` table.
    """

    INTENT = "INTENT"
    DISPATCHED = "DISPATCHED"
    RECONCILED = "RECONCILED"
    AMBIGUOUS = "AMBIGUOUS"
    RELEASED = "RELEASED"


class ReconcileVerdict(str, Enum):
    """The deterministic verdict a reconciliation produces for a dispatched effect.

    This is the *input* to :meth:`OutboxDispatcher.reconcile`: an injected probe
    (querying the provider by ``idempotency_key``) decides whether the external
    effect can be proven executed, proven not executed, or is ambiguous. The
    dispatcher's handling of each verdict is fully deterministic.
    """

    EXECUTED = "EXECUTED"  # provably took effect -> RECONCILED (R26.5)
    NOT_EXECUTED = "NOT_EXECUTED"  # provably did not -> safe to re-dispatch
    AMBIGUOUS = "AMBIGUOUS"  # cannot prove either way -> PAUSED_AMBIGUOUS_OUTCOME (R26.6)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class OutboxError(RuntimeError):
    """Base class for outbox protocol violations."""


class OutboxRecordNotFoundError(OutboxError):
    """Raised when an operation references an outbox row that does not exist."""

    def __init__(self, idempotency_key: str) -> None:
        self.idempotency_key = idempotency_key
        super().__init__(f"no outbox record for idempotency_key={idempotency_key!r}")


class IllegalOutboxPhaseError(OutboxError):
    """Raised when an operation is attempted from an illegal current phase.

    Carries the offending ``idempotency_key``, the ``current`` phase and the set
    of ``expected`` phases so callers can log a precise diagnostic.
    """

    def __init__(
        self, idempotency_key: str, current: OutboxPhase, expected: tuple[OutboxPhase, ...]
    ) -> None:
        self.idempotency_key = idempotency_key
        self.current = current
        self.expected = expected
        super().__init__(
            f"illegal outbox phase for {idempotency_key!r}: in {current.value!r}, "
            f"expected one of {[p.value for p in expected]!r}"
        )


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OutboxRecord:
    """A read-only snapshot of one ``side_effect_outbox`` row."""

    idempotency_key: str
    task_id: str
    side_effect_class: str
    phase: OutboxPhase
    result_hash: str | None
    created_at: str
    dispatched_at: str | None
    reconciled_at: str | None


@dataclass(frozen=True, slots=True)
class AmbiguousContext:
    """Input handed to the escalation interface boundary on an ambiguous outcome.

    Carries exactly what a downstream ``Escalation_Gateway`` (task 8) needs to
    build an Incident_Package - including the honest ``provider_side_uncertainty``
    boundary (R26.9) - without this module knowing anything about that gateway.
    """

    task_id: str
    idempotency_key: str
    failure_category: str
    reason: str
    provider_side_uncertainty: bool
    safe_resume_point: CheckpointRef | None = None


class OutboxEscalationHook(Protocol):
    """The minimal escalation boundary this module depends on (interface only).

    The concrete ``Escalation_Gateway`` (Incident_Package build + dedup) is spec
    task 8 / 8.3. The dispatcher only needs to *signal* that an ambiguous outcome
    must be force-escalated and obtain an opaque reference. Implementations must
    be deterministic for testability.
    """

    def __call__(self, ctx: AmbiguousContext) -> str | None:
        """Force-escalate ``ctx`` and return an opaque reference (or ``None``)."""
        ...


@dataclass
class RecordingOutboxEscalationHook:
    """A no-op :class:`OutboxEscalationHook` placeholder that records calls.

    Stands in for the task-8 ``Escalation_Gateway`` so the dispatcher is usable
    standalone and tests can assert that an ambiguous outcome forced exactly one
    escalation without the real gateway existing yet.
    """

    calls: list[AmbiguousContext] = field(default_factory=list)

    def __call__(self, ctx: AmbiguousContext) -> str:
        ref = f"outbox-escalation-{len(self.calls) + 1}"
        self.calls.append(ctx)
        return ref


@dataclass(frozen=True, slots=True)
class IntentOutcome:
    """Outcome of :meth:`OutboxDispatcher.record_intent` (R26.4 Intent phase)."""

    idempotency_key: str
    task_id: str
    phase: OutboxPhase
    created: bool
    reason: str


@dataclass(frozen=True, slots=True)
class DispatchOutcome:
    """Outcome of :meth:`OutboxDispatcher.dispatch` (R26.4 Dispatch phase)."""

    idempotency_key: str
    task_id: str
    phase: OutboxPhase
    dispatched: bool
    event_id: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class ReconcileOutcome:
    """Outcome of :meth:`OutboxDispatcher.reconcile` / :meth:`resolve_ambiguous`.

    Exactly one terminal disposition is described. ``auto_replay_forbidden`` is
    ``True`` for an ambiguous outcome to make the core invariant (R26.7 / R15.6)
    explicit to callers; ``safe_to_redispatch`` is ``True`` only when the effect
    was *proven not executed* (and therefore re-dispatching is safe).
    """

    idempotency_key: str
    task_id: str
    verdict: ReconcileVerdict
    phase: OutboxPhase
    reconciled: bool
    event_id: str | None
    ambiguous: bool
    auto_replay_forbidden: bool
    safe_to_redispatch: bool
    requires_escalation: bool
    escalation_ref: str | None
    provider_side_uncertainty: bool
    previous_task_state: TaskState
    new_task_state: TaskState
    reason: str


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
class OutboxDispatcher:
    """Three-phase outbox driver for Non_Idempotent_External_Effect (Req 26).

    Owns the ``side_effect_outbox`` rows and emits ``OUTBOX_DISPATCHED`` /
    ``OUTBOX_RECONCILED`` events. It reuses the shared fault state machine to
    compute task-state transitions and an injected escalation hook for the
    ambiguous-outcome boundary. It never auto-replays an ambiguous effect.

    Parameters
    ----------
    conn:
        The shared :class:`sqlite3.Connection` (schema already applied). The
        caller owns its lifecycle.
    event_store:
        Existing :class:`EventStore`; outbox phase changes and their audit
        events are committed atomically via :meth:`EventStore.append_in_tx`.
    project_id:
        Project the guarded effects belong to (carried on every emitted event).
    constitution_version:
        Active constitution version bound to emitted events (R29.2); ``>= 1``.
    escalation_hook:
        The escalation interface boundary (defaults to a recording placeholder).
    actor_id:
        ``actor_id`` recorded on emitted events.
    clock:
        Injectable UTC-aware "now" provider.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        event_store: EventStore,
        *,
        project_id: str,
        constitution_version: int = 1,
        escalation_hook: OutboxEscalationHook | None = None,
        actor_id: str = "outbox_dispatcher",
        clock: Clock | None = None,
    ) -> None:
        if constitution_version < 1:
            raise ValueError("constitution_version must be >= 1")
        self._conn = conn
        self._events = event_store
        self._project_id = project_id
        self._constitution_version = constitution_version
        self._escalation_hook: OutboxEscalationHook = (
            escalation_hook or RecordingOutboxEscalationHook()
        )
        self._actor_id = actor_id
        self._clock: Clock = clock or _utcnow

    # -- reads ----------------------------------------------------------------
    def get(self, idempotency_key: str) -> OutboxRecord | None:
        """Load an outbox row as an :class:`OutboxRecord`, or ``None`` if absent."""
        row = self._conn.execute(
            "SELECT idempotency_key, task_id, side_effect_class, phase, result_hash, "
            "created_at, dispatched_at, reconciled_at FROM side_effect_outbox "
            "WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        return OutboxRecord(
            idempotency_key=row["idempotency_key"],
            task_id=row["task_id"],
            side_effect_class=row["side_effect_class"],
            phase=OutboxPhase(row["phase"]),
            result_hash=row["result_hash"],
            created_at=row["created_at"],
            dispatched_at=row["dispatched_at"],
            reconciled_at=row["reconciled_at"],
        )

    def scan_unreconciled(self) -> tuple[OutboxRecord, ...]:
        """Return every outbox row still in ``INTENT`` or ``DISPATCHED`` (R24.6).

        These are exactly the records a crash-recovery scan must inspect: the
        side effect may or may not have taken effect, so they must be probed -
        never blindly redone (task 3.8 consumes this).
        """
        rows = self._conn.execute(
            "SELECT idempotency_key, task_id, side_effect_class, phase, result_hash, "
            "created_at, dispatched_at, reconciled_at FROM side_effect_outbox "
            "WHERE phase IN ('INTENT', 'DISPATCHED') "
            "ORDER BY created_at, idempotency_key"
        ).fetchall()
        return tuple(
            OutboxRecord(
                idempotency_key=r["idempotency_key"],
                task_id=r["task_id"],
                side_effect_class=r["side_effect_class"],
                phase=OutboxPhase(r["phase"]),
                result_hash=r["result_hash"],
                created_at=r["created_at"],
                dispatched_at=r["dispatched_at"],
                reconciled_at=r["reconciled_at"],
            )
            for r in rows
        )

    # -- Intent (R26.4) -------------------------------------------------------
    def record_intent(
        self,
        *,
        idempotency_key: str,
        task_id: str,
        side_effect_class: SideEffectClass = SideEffectClass.NON_IDEMPOTENT_EXTERNAL,
        created_at: datetime | None = None,
    ) -> IntentOutcome:
        """Persist the execution *intent* as an ``INTENT`` outbox row (R26.4).

        This is the first, independently-persistable phase: the intent is durably
        recorded *before* any external action is dispatched, so a crash between
        intent and dispatch leaves a recoverable record (task 3.8). Recording the
        same ``idempotency_key`` twice is idempotent (the existing row is kept).
        """
        ts = _dt_to_text(created_at or self._clock())
        existing = self.get(idempotency_key)
        if existing is not None:
            return IntentOutcome(
                idempotency_key=idempotency_key,
                task_id=existing.task_id,
                phase=existing.phase,
                created=False,
                reason=(
                    f"outbox record already exists in phase {existing.phase.value!r}; "
                    "intent is idempotent"
                ),
            )
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "INSERT INTO side_effect_outbox "
                "(idempotency_key, task_id, side_effect_class, phase, result_hash, created_at) "
                "VALUES (?, ?, ?, 'INTENT', NULL, ?)",
                (idempotency_key, task_id, side_effect_class.value, ts),
            )
            self._conn.commit()
        except Exception:  # noqa: BLE001 - release the write lock then re-raise
            self._conn.rollback()
            raise
        return IntentOutcome(
            idempotency_key=idempotency_key,
            task_id=task_id,
            phase=OutboxPhase.INTENT,
            created=True,
            reason="intent persisted (INTENT)",
        )

    # -- Dispatch (R26.4) -----------------------------------------------------
    def dispatch(
        self,
        idempotency_key: str,
        *,
        correlation_id: str | None = None,
        causation_id: str | None = None,
        created_at: datetime | None = None,
    ) -> DispatchOutcome:
        """Mark the effect ``DISPATCHED`` and emit ``OUTBOX_DISPATCHED`` (R26.4).

        Legal only from ``INTENT``. The phase change and its audit event are
        committed atomically (same transaction). Calling this after a dispatch
        is idempotent (no second event is emitted).
        """
        record = self._require(idempotency_key)
        if record.phase is OutboxPhase.DISPATCHED:
            return DispatchOutcome(
                idempotency_key=idempotency_key,
                task_id=record.task_id,
                phase=OutboxPhase.DISPATCHED,
                dispatched=False,
                event_id=None,
                reason="already DISPATCHED; dispatch is idempotent",
            )
        if record.phase is not OutboxPhase.INTENT:
            raise IllegalOutboxPhaseError(
                idempotency_key, record.phase, (OutboxPhase.INTENT,)
            )

        at = created_at or self._clock()
        event = self._make_event(
            task_id=record.task_id,
            event_type=EventType.OUTBOX_DISPATCHED,
            created_at=at,
            payload={"idempotency_key": idempotency_key, "phase": "DISPATCHED"},
            correlation_id=correlation_id or idempotency_key,
            causation_id=causation_id,
        )
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "UPDATE side_effect_outbox SET phase = 'DISPATCHED', dispatched_at = ? "
                "WHERE idempotency_key = ?",
                (_dt_to_text(at), idempotency_key),
            )
            self._events.append_in_tx(event)
            self._conn.commit()
        except Exception:  # noqa: BLE001
            self._conn.rollback()
            raise
        return DispatchOutcome(
            idempotency_key=idempotency_key,
            task_id=record.task_id,
            phase=OutboxPhase.DISPATCHED,
            dispatched=True,
            event_id=event.event_id,
            reason="dispatched (DISPATCHED) + OUTBOX_DISPATCHED emitted",
        )

    # -- Reconcile (R26.5 / R26.6) -------------------------------------------
    def reconcile(
        self,
        idempotency_key: str,
        verdict: ReconcileVerdict,
        *,
        result_hash: str | None = None,
        current_task_state: TaskState = TaskState.RUNNING,
        correlation_id: str | None = None,
        causation_id: str | None = None,
        created_at: datetime | None = None,
        failure_category: str = "ambiguous_outcome",
    ) -> ReconcileOutcome:
        """Reconcile a dispatched effect according to ``verdict`` (R26.5 / R26.6).

        * ``EXECUTED`` -> ``RECONCILED`` + ``OUTBOX_RECONCILED`` event (R26.5).
        * ``NOT_EXECUTED`` -> revert to ``INTENT`` (safe to re-dispatch); no event.
        * ``AMBIGUOUS`` -> ``AMBIGUOUS`` phase, move the task to
          ``PAUSED_AMBIGUOUS_OUTCOME`` (reusing the fault state machine), forbid
          automatic replay (R26.7), and force-escalate through the injected hook
          declaring ``provider_side_uncertainty`` (R26.9).

        Legal from ``INTENT`` or ``DISPATCHED``. A record already ``RECONCILED``
        is returned unchanged (idempotent).
        """
        record = self._require(idempotency_key)
        if record.phase is OutboxPhase.RECONCILED:
            return self._terminal_reconciled(record, current_task_state)
        if record.phase not in (OutboxPhase.INTENT, OutboxPhase.DISPATCHED):
            raise IllegalOutboxPhaseError(
                idempotency_key,
                record.phase,
                (OutboxPhase.INTENT, OutboxPhase.DISPATCHED),
            )

        if verdict is ReconcileVerdict.EXECUTED:
            return self._mark_reconciled(
                record,
                current_task_state=current_task_state,
                result_hash=result_hash,
                correlation_id=correlation_id,
                causation_id=causation_id,
                created_at=created_at,
                reason="reconcile confirmed executed (RECONCILED)",
            )
        if verdict is ReconcileVerdict.NOT_EXECUTED:
            return self._revert_to_intent(record, current_task_state)
        return self._mark_ambiguous(
            record,
            current_task_state=current_task_state,
            failure_category=failure_category,
            created_at=created_at,
        )

    # -- leaving PAUSED_AMBIGUOUS_OUTCOME (R26.8) ----------------------------
    def resolve_ambiguous(
        self,
        idempotency_key: str,
        *,
        executed: bool,
        result_hash: str | None = None,
        resolved_by: str = "human",
        current_task_state: TaskState = TaskState.PAUSED_AMBIGUOUS_OUTCOME,
        correlation_id: str | None = None,
        causation_id: str | None = None,
        created_at: datetime | None = None,
    ) -> ReconcileOutcome:
        """Leave ``AMBIGUOUS`` only after Human / deterministic adjudication (R26.8).

        * ``executed=True`` -> ``RECONCILED`` + ``OUTBOX_RECONCILED``; the task is
          released ``PAUSED_AMBIGUOUS_OUTCOME -> RUNNING`` (AMBIGUOUS_RESOLVED).
        * ``executed=False`` -> revert to ``INTENT`` (now provably safe to
          re-dispatch); the task is likewise released to ``RUNNING``.

        Legal only from ``AMBIGUOUS``: this is the *single* exit, enforcing that a
        task never leaves ``PAUSED_AMBIGUOUS_OUTCOME`` without a definite ruling.
        """
        record = self._require(idempotency_key)
        if record.phase is not OutboxPhase.AMBIGUOUS:
            raise IllegalOutboxPhaseError(
                idempotency_key, record.phase, (OutboxPhase.AMBIGUOUS,)
            )

        resolved_state = try_transition(
            current_task_state, FsmEvent.AMBIGUOUS_RESOLVED
        ).state
        if executed:
            return self._mark_reconciled(
                record,
                current_task_state=current_task_state,
                new_task_state=resolved_state,
                result_hash=result_hash,
                correlation_id=correlation_id,
                causation_id=causation_id,
                created_at=created_at,
                reason=f"ambiguous resolved by {resolved_by}: executed (RECONCILED)",
            )
        return self._revert_to_intent(
            record,
            current_task_state,
            new_task_state=resolved_state,
            reason=(
                f"ambiguous resolved by {resolved_by}: confirmed NOT executed; "
                "reverted to INTENT (safe to re-dispatch)"
            ),
        )

    # -- internal phase handlers ---------------------------------------------
    def _mark_reconciled(
        self,
        record: OutboxRecord,
        *,
        current_task_state: TaskState,
        new_task_state: TaskState | None = None,
        result_hash: str | None,
        correlation_id: str | None,
        causation_id: str | None,
        created_at: datetime | None,
        reason: str,
    ) -> ReconcileOutcome:
        at = created_at or self._clock()
        event = self._make_event(
            task_id=record.task_id,
            event_type=EventType.OUTBOX_RECONCILED,
            created_at=at,
            payload={
                "idempotency_key": record.idempotency_key,
                "phase": "RECONCILED",
                "result_hash": result_hash,
            },
            correlation_id=correlation_id or record.idempotency_key,
            causation_id=causation_id,
        )
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "UPDATE side_effect_outbox SET phase = 'RECONCILED', "
                "reconciled_at = ?, result_hash = COALESCE(?, result_hash) "
                "WHERE idempotency_key = ?",
                (_dt_to_text(at), result_hash, record.idempotency_key),
            )
            self._events.append_in_tx(event)
            self._conn.commit()
        except Exception:  # noqa: BLE001
            self._conn.rollback()
            raise
        return ReconcileOutcome(
            idempotency_key=record.idempotency_key,
            task_id=record.task_id,
            verdict=ReconcileVerdict.EXECUTED,
            phase=OutboxPhase.RECONCILED,
            reconciled=True,
            event_id=event.event_id,
            ambiguous=False,
            auto_replay_forbidden=False,
            safe_to_redispatch=False,
            requires_escalation=False,
            escalation_ref=None,
            provider_side_uncertainty=False,
            previous_task_state=current_task_state,
            new_task_state=new_task_state or current_task_state,
            reason=reason,
        )

    def _revert_to_intent(
        self,
        record: OutboxRecord,
        current_task_state: TaskState,
        *,
        new_task_state: TaskState | None = None,
        reason: str = "reconcile proved NOT executed; reverted to INTENT (safe to re-dispatch)",
    ) -> ReconcileOutcome:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "UPDATE side_effect_outbox SET phase = 'INTENT', dispatched_at = NULL "
                "WHERE idempotency_key = ?",
                (record.idempotency_key,),
            )
            self._conn.commit()
        except Exception:  # noqa: BLE001
            self._conn.rollback()
            raise
        return ReconcileOutcome(
            idempotency_key=record.idempotency_key,
            task_id=record.task_id,
            verdict=ReconcileVerdict.NOT_EXECUTED,
            phase=OutboxPhase.INTENT,
            reconciled=False,
            event_id=None,
            ambiguous=False,
            auto_replay_forbidden=False,
            safe_to_redispatch=True,
            requires_escalation=False,
            escalation_ref=None,
            provider_side_uncertainty=False,
            previous_task_state=current_task_state,
            new_task_state=new_task_state or current_task_state,
            reason=reason,
        )

    def _mark_ambiguous(
        self,
        record: OutboxRecord,
        *,
        current_task_state: TaskState,
        failure_category: str,
        created_at: datetime | None,
    ) -> ReconcileOutcome:
        """Set ``AMBIGUOUS``, pause the task, forbid replay and force-escalate (R26.6+)."""
        # 1. Persist the AMBIGUOUS phase (state-of-record); no auto-replay ever.
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "UPDATE side_effect_outbox SET phase = 'AMBIGUOUS' "
                "WHERE idempotency_key = ?",
                (record.idempotency_key,),
            )
            self._conn.commit()
        except Exception:  # noqa: BLE001
            self._conn.rollback()
            raise

        # 2. Move the owning task RUNNING -> PAUSED_AMBIGUOUS_OUTCOME (reuse FSM).
        transition = try_transition(current_task_state, FsmEvent.AMBIGUOUS_OUTCOME)
        new_state = transition.state

        # 3. Force-escalate through the interface boundary, declaring the honest
        #    provider-side uncertainty (R26.9). This module never builds the
        #    Incident_Package itself.
        ctx = AmbiguousContext(
            task_id=record.task_id,
            idempotency_key=record.idempotency_key,
            failure_category=failure_category,
            reason=(
                "non-idempotent external effect outcome is ambiguous "
                "(cannot prove executed/not executed); auto-replay forbidden (R26.7/R15.6)"
            ),
            provider_side_uncertainty=True,
        )
        escalation_ref = self._escalation_hook(ctx)

        return ReconcileOutcome(
            idempotency_key=record.idempotency_key,
            task_id=record.task_id,
            verdict=ReconcileVerdict.AMBIGUOUS,
            phase=OutboxPhase.AMBIGUOUS,
            reconciled=False,
            event_id=None,
            ambiguous=True,
            auto_replay_forbidden=True,
            safe_to_redispatch=False,
            requires_escalation=True,
            escalation_ref=escalation_ref,
            provider_side_uncertainty=True,
            previous_task_state=current_task_state,
            new_task_state=new_state,
            reason=(
                "ambiguous outcome: task paused (PAUSED_AMBIGUOUS_OUTCOME), "
                "auto-replay forbidden, force-escalated to human (R26.6/R26.7/R26.9)"
            ),
        )

    def _terminal_reconciled(
        self, record: OutboxRecord, current_task_state: TaskState
    ) -> ReconcileOutcome:
        return ReconcileOutcome(
            idempotency_key=record.idempotency_key,
            task_id=record.task_id,
            verdict=ReconcileVerdict.EXECUTED,
            phase=OutboxPhase.RECONCILED,
            reconciled=True,
            event_id=None,
            ambiguous=False,
            auto_replay_forbidden=False,
            safe_to_redispatch=False,
            requires_escalation=False,
            escalation_ref=None,
            provider_side_uncertainty=False,
            previous_task_state=current_task_state,
            new_task_state=current_task_state,
            reason="already RECONCILED; reconcile is idempotent",
        )

    # -- internals ------------------------------------------------------------
    def _require(self, idempotency_key: str) -> OutboxRecord:
        record = self.get(idempotency_key)
        if record is None:
            raise OutboxRecordNotFoundError(idempotency_key)
        return record

    def _make_event(
        self,
        *,
        task_id: str,
        event_type: EventType,
        created_at: datetime,
        payload: dict,
        correlation_id: str,
        causation_id: str | None,
    ) -> Event:
        return Event(
            event_id=uuid.uuid4().hex,
            project_id=self._project_id,
            task_id=task_id,
            event_type=event_type,
            payload_json=payload,
            created_at=created_at,
            actor_type="control_plane",
            actor_id=self._actor_id,
            constitution_version=self._constitution_version,
            correlation_id=correlation_id,
            causation_id=causation_id,
        )
