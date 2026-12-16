"""Idempotency dedup + Internal_State Exactly-Once + Idempotent Effectively-Once
(spec task 3.3, Req 15 / Req 26).

The :class:`SideEffectGuard` is the deterministic, **non-AI** control-plane core
that decides *how* a task's side effect is allowed to take effect, based on its
``side_effect_class`` (design.md "子系统 2：三层副作用安全语义与防重放" + "决策 4：
幂等字段落地"). It implements the first two of the three tiers; the third
(``Non_Idempotent_External_Effect`` → three-phase outbox) is **task 3.6** and is
left as a clearly-marked routing boundary here, not executed.

Three-tier mapping (design.md table; this module owns tiers 1 and 2):

* **Internal_State → Exactly_Once_State_Transition (R26.1 / R26.2).**
  :meth:`exactly_once_transition` performs, inside a single ``BEGIN IMMEDIATE``
  transaction, *precondition check → state mutation*, gated by the ``tasks``
  table primary key (the "唯一约束"). A request whose ``expected_from`` does not
  match the row's current state is **rejected**: the transaction is rolled back
  so the original state is preserved, and a ``STATE_TRANSITION_REJECTED`` event
  is appended (R26.2). Because a duplicate of an already-applied transition no
  longer matches its precondition, the same logical transition takes effect
  **exactly once** (Property 25).

* **Idempotent_External_Effect → Effectively_Once (R26.3 / R15.3).**
  :meth:`guard_idempotent` checks, *before* an idempotent external effect runs,
  whether the ``idempotency_key`` already has a completed record (a ``tasks``
  row whose ``result_hash`` is set, or a ``RECONCILED`` outbox row). If so the
  effect is **skipped - even if the previous receipt was never received**
  (R15.3). :meth:`record_result` writes ``result_hash`` after execution; the
  existing partial unique index ``ux_side_effect_once`` makes the completion
  marker at-most-once per ``idempotency_key`` at the database level (R26.3).

* **Non_Idempotent_External_Effect → Intent/Dispatch/Reconcile (R26.4+).**
  :meth:`route` reports that this tier requires the three-phase outbox; the
  actual outbox protocol is implemented by task 3.6. This module deliberately
  does not dispatch such effects.

Idempotency-field landing (R15.1 / 决策 4): :meth:`assign_task` allocates and
persists a task's ``task_id`` / ``attempt_id`` / ``idempotency_key`` /
``side_effect_level`` / ``side_effect_class`` / ``checkpoint_before_execution``,
and :meth:`record_result` records ``result_hash`` after execution.

Persistence is **reused, not rebuilt**: this module writes only to the existing
``tasks`` table (with its ``ux_side_effect_once`` index), reads the existing
``side_effect_outbox`` table, and appends every event through the existing
:class:`~dual_ai_orchestrator.persistence.event_store.EventStore` (the only
writable state sink, Req 33). It issues no DDL.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Callable

from dual_ai_orchestrator.common.models import (
    CheckpointRef,
    Event,
    EventType,
    SideEffectClass,
    SideEffectLevel,
    Task,
    TaskState,
)
from dual_ai_orchestrator.persistence.event_store import EventStore

__all__ = [
    "SideEffectSemantics",
    "IdempotencyDecision",
    "ResultRecord",
    "StateTransitionResult",
    "SideEffectRoute",
    "TaskNotFoundError",
    "SideEffectGuard",
    "derive_idempotency_key",
    "compute_result_hash",
]

#: Injectable UTC-aware "now" provider (mirrors the LeaseManager convention).
Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    """Default clock: timezone-aware UTC now (injectable for tests)."""
    return datetime.now(timezone.utc)


def _state_value(state: TaskState | str) -> str:
    """Normalise a :class:`TaskState` or raw string to its stored string value."""
    return state.value if isinstance(state, TaskState) else str(state)


def derive_idempotency_key(namespace: str, payload: object) -> str:
    """Derive a stable ``idempotency_key`` from a logical-operation semantic.

    Per 决策 4 the key is derived from the *logical operation* (e.g.
    ``experiment:{config_hash}`` / ``email:{recipient}:{content_hash}``) and must
    stay **identical across retries of the same logical operation** so it is the
    sole dedup anchor. The payload is serialised deterministically
    (``sort_keys=True``) before hashing so equal logical inputs always yield the
    same key, independent of dict ordering.
    """
    if not namespace:
        raise ValueError("namespace must be a non-empty string")
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()
    return f"{namespace}:{digest}"


def compute_result_hash(payload: object) -> str:
    """Compute a deterministic ``result_hash`` fingerprint for a result (R15.5).

    Uses the same stable serialisation as :func:`derive_idempotency_key` so the
    same logical result always fingerprints to the same hash, enabling later
    comparison / dedup.
    """
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


class SideEffectSemantics(str, Enum):
    """Which "only-once" semantics a ``side_effect_class`` is routed to (Req 26)."""

    EXACTLY_ONCE_STATE_TRANSITION = "Exactly_Once_State_Transition"
    EFFECTIVELY_ONCE = "Effectively_Once_External_Effect"
    INTENT_DISPATCH_RECONCILE = "Intent_Dispatch_Reconcile"


@dataclass(frozen=True, slots=True)
class IdempotencyDecision:
    """Outcome of :meth:`SideEffectGuard.guard_idempotent` (R15.2 / R15.3 / R26.3).

    ``should_execute`` is ``False`` when the ``idempotency_key`` already has a
    completed record, meaning the effect must be **skipped even if the previous
    receipt was never received**. ``existing_result_hash`` carries the prior
    completion fingerprint when known.
    """

    idempotency_key: str
    should_execute: bool
    reason: str
    existing_result_hash: str | None = None


@dataclass(frozen=True, slots=True)
class ResultRecord:
    """Outcome of :meth:`SideEffectGuard.record_result` (R15.5 / R26.3).

    ``recorded`` is ``True`` when this call wrote the completion marker.
    ``duplicate`` is ``True`` when a *different* task row already holds the
    completion marker for the same ``idempotency_key`` (the ``ux_side_effect_once``
    index rejected a second completion) - the at-most-once guarantee held and no
    new effect was recorded.
    """

    task_id: str
    attempt_id: str
    idempotency_key: str
    result_hash: str
    recorded: bool
    duplicate: bool
    reason: str


@dataclass(frozen=True, slots=True)
class StateTransitionResult:
    """Outcome of :meth:`SideEffectGuard.exactly_once_transition` (R26.1 / R26.2).

    ``applied`` is ``True`` only when the precondition matched and the state was
    advanced. ``rejected`` is ``True`` when the precondition did not match: the
    original state is preserved (``current_state`` == ``from_state_observed``)
    and a ``STATE_TRANSITION_REJECTED`` event was appended
    (``rejection_event_id``).
    """

    task_id: str
    attempt_id: str
    expected_from: str
    requested_to: str
    from_state_observed: str
    current_state: str
    applied: bool
    rejected: bool
    reason: str
    rejection_event_id: str | None = None


@dataclass(frozen=True, slots=True)
class SideEffectRoute:
    """Routing decision produced by :meth:`SideEffectGuard.route`.

    Reports the :class:`SideEffectSemantics` a task's ``side_effect_class`` maps
    to. For ``Idempotent_External_Effect`` it carries the pre-execution
    :class:`IdempotencyDecision`. For ``Non_Idempotent_External_Effect`` it sets
    ``requires_outbox`` - the three-phase outbox protocol is handled by task 3.6,
    not here.
    """

    task_id: str
    side_effect_class: SideEffectClass
    semantics: SideEffectSemantics
    idempotency_decision: IdempotencyDecision | None = None
    requires_outbox: bool = False


class TaskNotFoundError(KeyError):
    """Raised when a guard operation references a task row that does not exist."""

    def __init__(self, task_id: str, attempt_id: str) -> None:
        self.task_id = task_id
        self.attempt_id = attempt_id
        super().__init__(
            f"task row not found: task_id={task_id!r} attempt_id={attempt_id!r}"
        )


class SideEffectGuard:
    """Deterministic side-effect safety authority over the ``tasks`` table.

    Implements idempotency-field landing (R15.1), Internal_State
    Exactly-Once_State_Transition (R26.1 / R26.2) and Idempotent_External_Effect
    Effectively-Once dedup (R15.2 / R15.3 / R26.3). The three-phase outbox for
    Non_Idempotent_External_Effect is task 3.6.

    Parameters
    ----------
    conn:
        The shared :class:`sqlite3.Connection` (schema already applied). The
        caller owns its lifecycle.
    event_store:
        Existing :class:`EventStore` used to append ``STATE_TRANSITION_REJECTED``
        events (the only writable state sink, Req 33).
    project_id:
        Project the guarded tasks belong to (carried on every emitted event).
    constitution_version:
        Active constitution version bound to emitted events (R29.2); ``>= 1``.
    actor_id:
        ``actor_id`` recorded on emitted events (defaults to ``side_effect_guard``).
    clock:
        Injectable UTC-aware "now" provider (defaults to :func:`_utcnow`).
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        event_store: EventStore,
        *,
        project_id: str,
        constitution_version: int = 1,
        actor_id: str = "side_effect_guard",
        clock: Clock | None = None,
    ) -> None:
        if constitution_version < 1:
            raise ValueError("constitution_version must be >= 1")
        self._conn = conn
        self._events = event_store
        self._project_id = project_id
        self._constitution_version = constitution_version
        self._actor_id = actor_id
        self._clock: Clock = clock or _utcnow

    # -- idempotency-field landing (R15.1 / 决策 4) --------------------------
    def assign_task(
        self,
        *,
        task_id: str,
        idempotency_key: str,
        side_effect_class: SideEffectClass,
        side_effect_level: SideEffectLevel,
        attempt_id: str | None = None,
        state: TaskState = TaskState.PENDING,
        checkpoint_before_execution: CheckpointRef | None = None,
    ) -> Task:
        """Allocate and persist a task's idempotency / side-effect fields (R15.1).

        Inserts a ``tasks`` row carrying ``task_id`` / ``attempt_id`` /
        ``idempotency_key`` / ``side_effect_level`` / ``side_effect_class`` /
        ``checkpoint_before_execution`` (``result_hash`` is recorded later by
        :meth:`record_result`). A fresh ``attempt_id`` is generated when not
        supplied. Returns the constructed :class:`Task`.
        """
        attempt = attempt_id or uuid.uuid4().hex
        task = Task(
            task_id=task_id,
            attempt_id=attempt,
            idempotency_key=idempotency_key,
            side_effect_level=side_effect_level,
            side_effect_class=side_effect_class,
            checkpoint_before_execution=checkpoint_before_execution,
            result_hash=None,
            state=state,
        )
        ckpt_text = (
            checkpoint_before_execution.model_dump_json()
            if checkpoint_before_execution is not None
            else None
        )
        try:
            self._conn.execute(
                "INSERT INTO tasks ("
                "task_id, attempt_id, idempotency_key, side_effect_level, "
                "side_effect_class, checkpoint_before_execution, result_hash, state"
                ") VALUES (?, ?, ?, ?, ?, ?, NULL, ?)",
                (
                    task.task_id,
                    task.attempt_id,
                    task.idempotency_key,
                    task.side_effect_level.value,
                    task.side_effect_class.value,
                    ckpt_text,
                    _state_value(task.state),
                ),
            )
            self._conn.commit()
        except sqlite3.IntegrityError as exc:
            self._conn.rollback()
            raise ValueError(
                f"task ({task_id!r}, {attempt!r}) already exists: {exc}"
            ) from exc
        return task

    def record_result(
        self, task_id: str, attempt_id: str, result_hash: str
    ) -> ResultRecord:
        """Record ``result_hash`` after execution (R15.5); enforce at-most-once.

        The partial unique index ``ux_side_effect_once`` permits at most one
        ``tasks`` row per ``idempotency_key`` to carry a non-null ``result_hash``.
        When a *different* attempt for the same key has already completed, the
        write conflicts and is reported as ``duplicate=True`` (the at-most-once
        guarantee for Idempotent_External_Effect held, R26.3); the call does not
        overwrite the prior completion.
        """
        row = self._conn.execute(
            "SELECT idempotency_key, result_hash FROM tasks "
            "WHERE task_id = ? AND attempt_id = ?",
            (task_id, attempt_id),
        ).fetchone()
        if row is None:
            raise TaskNotFoundError(task_id, attempt_id)

        idempotency_key = row["idempotency_key"]
        try:
            self._conn.execute(
                "UPDATE tasks SET result_hash = ? WHERE task_id = ? AND attempt_id = ?",
                (result_hash, task_id, attempt_id),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            # ux_side_effect_once rejected a second completion for this key: the
            # idempotent external effect is already recorded as done (R26.3).
            self._conn.rollback()
            return ResultRecord(
                task_id=task_id,
                attempt_id=attempt_id,
                idempotency_key=idempotency_key,
                result_hash=result_hash,
                recorded=False,
                duplicate=True,
                reason=(
                    f"idempotency_key {idempotency_key!r} already has a completed "
                    "record; at-most-once preserved (ux_side_effect_once)"
                ),
            )
        return ResultRecord(
            task_id=task_id,
            attempt_id=attempt_id,
            idempotency_key=idempotency_key,
            result_hash=result_hash,
            recorded=True,
            duplicate=False,
            reason="result_hash recorded",
        )

    # -- Idempotent_External_Effect → Effectively_Once (R15.2/R15.3/R26.3) ---
    def is_completed(self, idempotency_key: str) -> tuple[bool, str | None]:
        """Has ``idempotency_key`` already completed? Returns ``(done, hash)``.

        A key is complete when a ``tasks`` row holds a non-null ``result_hash``
        for it, or a ``side_effect_outbox`` row for it has reached ``RECONCILED``
        (the three-phase terminal state, task 3.6). This is the sole dedup anchor
        for Effectively_Once.
        """
        row = self._conn.execute(
            "SELECT result_hash FROM tasks "
            "WHERE idempotency_key = ? AND result_hash IS NOT NULL LIMIT 1",
            (idempotency_key,),
        ).fetchone()
        if row is not None:
            return True, row["result_hash"]

        outbox = self._conn.execute(
            "SELECT result_hash FROM side_effect_outbox "
            "WHERE idempotency_key = ? AND phase = 'RECONCILED' LIMIT 1",
            (idempotency_key,),
        ).fetchone()
        if outbox is not None:
            return True, outbox["result_hash"]
        return False, None

    def guard_idempotent(self, task: Task) -> IdempotencyDecision:
        """Decide whether an Idempotent_External_Effect should run (R15.2/R15.3).

        Before executing, look up the ``idempotency_key``: if it already has a
        completed record the effect is **skipped even if the previous receipt was
        never received** (R15.3 / R26.3); otherwise it may execute. Pure read -
        never mutates state.
        """
        done, existing_hash = self.is_completed(task.idempotency_key)
        if done:
            return IdempotencyDecision(
                idempotency_key=task.idempotency_key,
                should_execute=False,
                reason=(
                    "idempotency_key already completed; skipping to keep the "
                    "external effect Effectively_Once (R15.3/R26.3)"
                ),
                existing_result_hash=existing_hash,
            )
        return IdempotencyDecision(
            idempotency_key=task.idempotency_key,
            should_execute=True,
            reason="no completed record for idempotency_key; safe to execute once",
        )

    # -- Internal_State → Exactly_Once_State_Transition (R26.1 / R26.2) ------
    def exactly_once_transition(
        self,
        task_id: str,
        attempt_id: str,
        *,
        expected_from: TaskState | str,
        to_state: TaskState | str,
        causation_id: str | None = None,
        correlation_id: str | None = None,
        payload: dict | None = None,
    ) -> StateTransitionResult:
        """Apply an Internal_State transition exactly once (R26.1 / R26.2).

        Inside a single ``BEGIN IMMEDIATE`` transaction this reads the row's
        current state, and **only if it equals ``expected_from``** advances it to
        ``to_state`` and commits (the primary key is the "唯一约束", the
        transaction the isolation boundary, ``expected_from`` the precondition).

        When the precondition does not match, the transaction is rolled back so
        the original state is preserved, and a ``STATE_TRANSITION_REJECTED`` event
        is appended (R26.2). Because a duplicate of an already-applied transition
        no longer matches its precondition, the same logical transition takes
        effect **exactly once** (Property 25) and concurrent racers serialise on
        the write lock so only the first wins.
        """
        expected = _state_value(expected_from)
        target = _state_value(to_state)

        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT state FROM tasks WHERE task_id = ? AND attempt_id = ?",
                (task_id, attempt_id),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise TaskNotFoundError(task_id, attempt_id)

            current = row["state"]
            if current == expected:
                conn.execute(
                    "UPDATE tasks SET state = ? "
                    "WHERE task_id = ? AND attempt_id = ?",
                    (target, task_id, attempt_id),
                )
                conn.commit()
                return StateTransitionResult(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    expected_from=expected,
                    requested_to=target,
                    from_state_observed=current,
                    current_state=target,
                    applied=True,
                    rejected=False,
                    reason="precondition matched; transition applied exactly once",
                )

            # Precondition mismatch: keep original state, record the rejection.
            conn.rollback()
        except TaskNotFoundError:
            raise
        except Exception:  # noqa: BLE001 - ensure the write lock is released
            conn.rollback()
            raise

        rejection_event = self._make_event(
            task_id=task_id,
            event_type=EventType.STATE_TRANSITION_REJECTED,
            created_at=self._clock(),
            payload={
                "task_id": task_id,
                "attempt_id": attempt_id,
                "expected_from": expected,
                "requested_to": target,
                "actual_current": current,
                "reason": "precondition_mismatch",
                **(payload or {}),
            },
            correlation_id=correlation_id or task_id,
            causation_id=causation_id,
        )
        self._events.append(rejection_event)
        return StateTransitionResult(
            task_id=task_id,
            attempt_id=attempt_id,
            expected_from=expected,
            requested_to=target,
            from_state_observed=current,
            current_state=current,
            applied=False,
            rejected=True,
            reason=(
                f"precondition mismatch (expected {expected!r}, found {current!r}); "
                "transition rejected, original state preserved (R26.2)"
            ),
            rejection_event_id=rejection_event.event_id,
        )

    # -- routing boundary (Req 26 three-tier dispatch) -----------------------
    def route(self, task: Task) -> SideEffectRoute:
        """Map a task's ``side_effect_class`` to its only-once semantics (Req 26).

        * ``Internal_State`` → Exactly_Once_State_Transition (use
          :meth:`exactly_once_transition`).
        * ``Idempotent_External_Effect`` → Effectively_Once, carrying the
          pre-execution :meth:`guard_idempotent` decision.
        * ``Non_Idempotent_External_Effect`` → Intent/Dispatch/Reconcile with
          ``requires_outbox=True`` (the three-phase outbox is **task 3.6**; this
          method never dispatches such an effect).
        """
        sec = task.side_effect_class
        if sec is SideEffectClass.INTERNAL_STATE:
            return SideEffectRoute(
                task_id=task.task_id,
                side_effect_class=sec,
                semantics=SideEffectSemantics.EXACTLY_ONCE_STATE_TRANSITION,
            )
        if sec is SideEffectClass.IDEMPOTENT_EXTERNAL:
            return SideEffectRoute(
                task_id=task.task_id,
                side_effect_class=sec,
                semantics=SideEffectSemantics.EFFECTIVELY_ONCE,
                idempotency_decision=self.guard_idempotent(task),
            )
        # Non_Idempotent_External_Effect: defer to the three-phase outbox (3.6).
        return SideEffectRoute(
            task_id=task.task_id,
            side_effect_class=sec,
            semantics=SideEffectSemantics.INTENT_DISPATCH_RECONCILE,
            requires_outbox=True,
        )

    # -- reads ----------------------------------------------------------------
    def get_task(self, task_id: str, attempt_id: str) -> Task | None:
        """Load a persisted task row as a :class:`Task`, or ``None`` if absent."""
        row = self._conn.execute(
            "SELECT task_id, attempt_id, idempotency_key, side_effect_level, "
            "side_effect_class, checkpoint_before_execution, result_hash, state "
            "FROM tasks WHERE task_id = ? AND attempt_id = ?",
            (task_id, attempt_id),
        ).fetchone()
        if row is None:
            return None
        ckpt = row["checkpoint_before_execution"]
        return Task(
            task_id=row["task_id"],
            attempt_id=row["attempt_id"],
            idempotency_key=row["idempotency_key"],
            side_effect_level=SideEffectLevel(row["side_effect_level"]),
            side_effect_class=SideEffectClass(row["side_effect_class"]),
            checkpoint_before_execution=(
                CheckpointRef.model_validate_json(ckpt) if ckpt is not None else None
            ),
            result_hash=row["result_hash"],
            state=TaskState(row["state"]),
        )

    # -- internals ------------------------------------------------------------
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
