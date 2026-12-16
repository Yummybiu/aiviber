"""Crash-recovery coordination: resume without repeating cycles or side effects
(spec task 3.8, Req 24.6 / 15.4 / 16.3 / 11.8).

This module is the deterministic, **non-AI** control-plane core that ties the
atomic checkpoint (task 3.1) and the three-phase outbox (task 3.6) together into
a safe recovery procedure, realising design.md "决策 2"（恢复时扫描 outbox，绝不
盲目重做）。

Two load-bearing guarantees:

* **Resume from the *next* cycle (R24.6 / R16.3 / R11.8).** Recovery reads the
  latest complete checkpoint via
  :class:`~dual_ai_orchestrator.persistence.checkpoint_store.CheckpointStore` and
  resumes from ``last_persisted_cycle + 1`` - never re-executing an
  already-persisted Cycle.

* **Never blindly redo a side effect (R15.4 / R26.7).** It scans the outbox for
  records still in ``INTENT`` / ``DISPATCHED`` (i.e. not yet ``RECONCILED``) and,
  for each, asks an injected **probe** to detect the *real* status of the
  external effect by ``idempotency_key``. The probe's verdict is fed to the
  :class:`~dual_ai_orchestrator.control_plane.outbox_dispatcher.OutboxDispatcher`:
  proven-executed records are reconciled, proven-not-executed records are made
  re-dispatchable, and **ambiguous records move the task to
  ``PAUSED_AMBIGUOUS_OUTCOME`` and are force-escalated** - never re-run.

The probe is an injected interface boundary (a deterministic stub / fake backend
in tests); this module performs no I/O against any real provider and imports no
Provider SDK. Reconciliation, event emission and escalation are delegated to the
existing :class:`OutboxDispatcher` (reused, not rebuilt).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from dual_ai_orchestrator.common.models import CheckpointRef, TaskState
from dual_ai_orchestrator.control_plane.outbox_dispatcher import (
    OutboxDispatcher,
    OutboxPhase,
    OutboxRecord,
    ReconcileOutcome,
    ReconcileVerdict,
)
from dual_ai_orchestrator.persistence.checkpoint_store import (
    CheckpointStore,
    RecoveryResult,
)

__all__ = [
    "RecoveryProbe",
    "TaskStateResolver",
    "OutboxResolution",
    "RecoveryPlan",
    "RecoveryCoordinator",
]

#: Injected boundary that detects the *real* status of an external effect by its
#: ``idempotency_key`` (and its scanned outbox phase). Deterministic for tests.
RecoveryProbe = Callable[[str, OutboxPhase], ReconcileVerdict]

#: Optional resolver giving the current task state for an outbox record's task.
#: Defaults to ``RUNNING`` (the state a task is presumed to be resuming into).
TaskStateResolver = Callable[[str], TaskState]


@dataclass(frozen=True, slots=True)
class OutboxResolution:
    """How one scanned-unreconciled outbox record was resolved during recovery."""

    idempotency_key: str
    task_id: str
    scanned_phase: OutboxPhase
    verdict: ReconcileVerdict
    outcome: ReconcileOutcome


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    """The deterministic result of a crash-recovery pass for a Work_Session.

    ``resume_from_cycle`` is the cycle the session should continue from
    (``last_persisted_cycle + 1``), or ``None`` when there is no complete
    checkpoint to resume from (R24.5). ``resolutions`` records every probed
    outbox record; ``paused_tasks`` / ``escalations`` summarise the tasks that
    entered ``PAUSED_AMBIGUOUS_OUTCOME`` and were force-escalated.
    """

    session_id: str
    recovered: bool
    message: str
    checkpoint: CheckpointRef | None
    last_persisted_cycle: int | None
    resume_from_cycle: int | None
    resolutions: tuple[OutboxResolution, ...]
    paused_tasks: tuple[str, ...]
    escalations: tuple[str, ...]


class RecoveryCoordinator:
    """Resume a Work_Session safely after a crash (Req 24.6 / 15.4 / 16.3).

    Reuses :class:`CheckpointStore` for checkpoint recovery and
    :class:`OutboxDispatcher` for outbox reconciliation/escalation. It owns no
    persistence of its own and makes no AI call.
    """

    def __init__(
        self,
        checkpoint_store: CheckpointStore,
        outbox_dispatcher: OutboxDispatcher,
    ) -> None:
        self._checkpoints = checkpoint_store
        self._outbox = outbox_dispatcher

    def recover(
        self,
        session_id: str,
        *,
        probe: RecoveryProbe,
        task_state_resolver: TaskStateResolver | None = None,
    ) -> RecoveryPlan:
        """Plan a safe resume for ``session_id`` (no repeated cycles or effects).

        1. Load the latest complete checkpoint; resume from the *next* cycle
           (R24.6). With no checkpoint, report ``recovered=False`` (R24.5) but
           still scan the outbox so no dangling effect is left un-probed.
        2. Scan ``INTENT`` / ``DISPATCHED`` outbox records and probe each by
           ``idempotency_key`` (R15.4). Feed the verdict to the dispatcher:
           reconcile proven effects, make proven-not-executed re-dispatchable,
           and pause+escalate ambiguous ones - **never blindly redo** (R26.7).
        """
        recovery: RecoveryResult = self._checkpoints.recover(session_id)

        last_cycle: int | None = None
        resume_from_cycle: int | None = None
        if recovery.recovered and recovery.checkpoint is not None:
            last_cycle = recovery.checkpoint.cycle_seq
            resume_from_cycle = last_cycle + 1

        resolutions: list[OutboxResolution] = []
        paused: list[str] = []
        escalations: list[str] = []

        for record in self._outbox.scan_unreconciled():
            current_state = (
                task_state_resolver(record.task_id)
                if task_state_resolver is not None
                else TaskState.RUNNING
            )
            verdict = probe(record.idempotency_key, record.phase)
            outcome = self._outbox.reconcile(
                record.idempotency_key,
                verdict,
                current_task_state=current_state,
                failure_category="recovery_ambiguous_outcome",
            )
            resolutions.append(
                OutboxResolution(
                    idempotency_key=record.idempotency_key,
                    task_id=record.task_id,
                    scanned_phase=record.phase,
                    verdict=verdict,
                    outcome=outcome,
                )
            )
            if outcome.ambiguous:
                paused.append(record.task_id)
                if outcome.escalation_ref is not None:
                    escalations.append(outcome.escalation_ref)

        return RecoveryPlan(
            session_id=session_id,
            recovered=recovery.recovered,
            message=recovery.message,
            checkpoint=recovery.checkpoint,
            last_persisted_cycle=last_cycle,
            resume_from_cycle=resume_from_cycle,
            resolutions=tuple(resolutions),
            paused_tasks=tuple(paused),
            escalations=tuple(escalations),
        )
