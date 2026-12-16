"""Degraded Running safety constraints + post-recovery re-review (spec task 19.1).

This module is **pure deterministic control-plane logic**. It performs no AI
calls, imports no Provider SDK, and makes no semantic judgement. It realises
design.md "子系统：降级运行约束" and Requirement 14, validated by Property 10.

What Requirement 14 demands (and this module enforces):

* **R14.1 - no critical-claim modification while DEGRADED_RUNNING.** While a task
  sits in :attr:`~dual_ai_orchestrator.common.models.TaskState.DEGRADED_RUNNING`,
  any operation that modifies a critical / core claim is rejected.
* **R14.2 - no irreversible operation while DEGRADED_RUNNING.** Any irreversible
  operation is rejected in the same state.
* **R14.3 - mark degraded outputs for re-review.** When an Artifact is produced
  during DEGRADED_RUNNING, it is marked in the Run_Log as needing to be
  re-submitted to the Verifier *after* the task returns to normal running.
* **R14.4 - re-trigger Verifier on recovery.** When the task transitions
  ``DEGRADED_RUNNING -> RUNNING`` (capability restored), the outputs marked
  during the degraded window are collected and returned as the "needs re-review"
  list so the caller can re-trigger Verifier review.

Interface boundaries (reuse, never re-implement):

* **Task state** comes from the fault state machine. This module reuses
  :class:`~dual_ai_orchestrator.common.models.TaskState` and the legal
  ``DEGRADED_RUNNING -> RUNNING`` edge (driven by
  :data:`~dual_ai_orchestrator.control_plane.fault_state_machine.FsmEvent.CAPABILITY_RESTORED`,
  R14.4) defined in
  :mod:`dual_ai_orchestrator.control_plane.fault_state_machine`; it never
  re-derives the transition table.
* **Action taxonomy / irreversibility** is owned by the Permission_Gate. This
  module reuses the existing
  :class:`~dual_ai_orchestrator.control_plane.permission_gate.Action` /
  :class:`~dual_ai_orchestrator.control_plane.permission_gate.ActionKind`
  taxonomy and the canonical reversibility tier
  :class:`~dual_ai_orchestrator.common.models.SideEffectLevel`; the
  irreversible / critical-claim predicates are thin projections over those
  single sources of truth, not a second classifier.
* **Marking** is written through the existing
  :class:`~dual_ai_orchestrator.persistence.run_log.RunLog` (the canonical
  Run_Log surface, R14.3); this module issues no DDL and opens no connection.
* **Verifier re-review** is expressed purely as a returned list of outputs
  (:class:`PendingReview` / :class:`ReReviewBatch`); the Verifier itself is *not*
  implemented or invoked here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

from dual_ai_orchestrator.common.models import (
    Artifact,
    SideEffectLevel,
    TaskState,
)
from dual_ai_orchestrator.control_plane.fault_state_machine import (
    FsmEvent,
    is_legal_transition,
)
from dual_ai_orchestrator.control_plane.permission_gate import (
    Action,
    ActionKind,
)
from dual_ai_orchestrator.persistence.run_log import RunLog

__all__ = [
    "ENTRY_DEGRADED_REVIEW_PENDING",
    "ENTRY_DEGRADED_REVIEW_RETRIGGERED",
    "CRITICAL_CLAIM_ACTION_KINDS",
    "IRREVERSIBLE_ACTION_KINDS",
    "DegradedViolation",
    "DegradedDecision",
    "ReviewMark",
    "PendingReview",
    "ReReviewBatch",
    "modifies_critical_claim",
    "is_irreversible_operation",
    "DegradedRunningGuard",
]


# ---------------------------------------------------------------------------
# Run_Log entry types for degraded-window output marking (R14.3 / R14.4).
# Stored verbatim in ``run_log.entry_type`` and used as the retrieval filter.
# ---------------------------------------------------------------------------
#: An Artifact produced during DEGRADED_RUNNING needing post-recovery re-review.
ENTRY_DEGRADED_REVIEW_PENDING = "DEGRADED_REVIEW_PENDING"
#: A previously-pending output whose Verifier re-review was re-triggered on
#: recovery; written so the same output is never re-triggered twice (R14.4).
ENTRY_DEGRADED_REVIEW_RETRIGGERED = "DEGRADED_REVIEW_RETRIGGERED"

#: Human-readable note recorded with every pending mark (R14.3 wording).
_REVIEW_NOTE = "需在恢复正常运行后重新交由 Verifier 复核"

# ---------------------------------------------------------------------------
# Action-kind projections over the Permission_Gate taxonomy (reuse, not a new
# classifier). These reference existing ActionKind members so the gate remains
# the single source of truth for what each action *is*.
# ---------------------------------------------------------------------------
#: Kinds that modify a critical / core claim (R14.1). Subset of the gate's
#: claim-affecting kinds.
CRITICAL_CLAIM_ACTION_KINDS: frozenset[ActionKind] = frozenset(
    {
        ActionKind.MODIFY_CORE_CLAIM,
        ActionKind.RAISE_CLAIM_STRENGTH,
        ActionKind.ELEVATE_PHENOMENON_TO_CONCLUSION,
    }
)

#: Genuinely irreversible / outward action kinds (R14.2). Subset of the gate's
#: P4 "不可逆 / 对外" set, excluding the P4 *signals* (e.g. suspected
#: contamination) that are escalation triggers rather than executable effects.
IRREVERSIBLE_ACTION_KINDS: frozenset[ActionKind] = frozenset(
    {
        ActionKind.PUBLISH_EXTERNAL,
        ActionKind.IRREVERSIBLE_DELETE,
        ActionKind.PURCHASE_TOPUP,
        ActionKind.PAPER_SUBMISSION,
        ActionKind.SEND_EMAIL_TO_AUTHOR_OR_EDITOR,
    }
)


class DegradedViolation(str, Enum):
    """Why an operation was rejected under DEGRADED_RUNNING."""

    CRITICAL_CLAIM_MODIFICATION = "CRITICAL_CLAIM_MODIFICATION"  # R14.1
    IRREVERSIBLE_OPERATION = "IRREVERSIBLE_OPERATION"  # R14.2


@dataclass(frozen=True, slots=True)
class DegradedDecision:
    """Outcome of authorizing one operation against the degraded constraints.

    ``allowed`` is ``True`` when the operation may proceed. On rejection
    ``violation`` names which R14 constraint blocked it and ``reason`` explains
    why; on allow both are ``None``/explanatory.
    """

    allowed: bool
    reason: str
    violation: DegradedViolation | None = None


@dataclass(frozen=True, slots=True)
class ReviewMark:
    """Record of an Artifact marked for post-recovery re-review (R14.3)."""

    session_id: str
    artifact_id: str
    version: int
    note: str
    ts_ms: str


@dataclass(frozen=True, slots=True)
class PendingReview:
    """One output awaiting Verifier re-review after recovery (R14.3 / R14.4)."""

    artifact_id: str
    version: int
    note: str
    marked_at: str


@dataclass(frozen=True, slots=True)
class ReReviewBatch:
    """The "needs re-review" list returned on recovery (R14.4).

    This is the interface to the Verifier: it carries *what* must be re-reviewed,
    not the review itself. ``triggered`` is ``False`` when the supplied
    transition is not a ``DEGRADED_RUNNING -> RUNNING`` recovery, in which case
    ``pending`` is empty.
    """

    triggered: bool
    session_id: str
    pending: tuple[PendingReview, ...]
    reason: str


def modifies_critical_claim(action: Action) -> bool:
    """Whether ``action`` modifies a critical / core claim (R14.1).

    A thin projection over the Permission_Gate action taxonomy
    (:data:`CRITICAL_CLAIM_ACTION_KINDS`); the gate remains the single source of
    truth for what each :class:`ActionKind` means.
    """
    return action.kind in CRITICAL_CLAIM_ACTION_KINDS


def is_irreversible_operation(
    action: Action, *, side_effect_level: SideEffectLevel | None = None
) -> bool:
    """Whether ``action`` is irreversible (R14.2).

    Reuses two existing single sources of truth, never a new classifier:

    * the Permission_Gate's irreversible / outward action kinds
      (:data:`IRREVERSIBLE_ACTION_KINDS`); and
    * the canonical reversibility tier
      :class:`~dual_ai_orchestrator.common.models.SideEffectLevel` - when the
      caller supplies the operation's ``side_effect_level``,
      :attr:`SideEffectLevel.IRREVERSIBLE_COSTLY` is treated as irreversible.

    An operation is irreversible if *either* anchor says so (bias to safety).
    """
    if action.kind in IRREVERSIBLE_ACTION_KINDS:
        return True
    if side_effect_level is SideEffectLevel.IRREVERSIBLE_COSTLY:
        return True
    return False


class DegradedRunningGuard:
    """Enforces Requirement 14's degraded-running constraints (deterministic).

    The guard is stateless beyond its (optional) Run_Log handle: every decision
    is a pure function of the supplied task state and operation, and every mark
    is persisted to the Run_Log so recovery can reconstruct the re-review list
    from the canonical record (no hidden in-memory registry).

    Parameters
    ----------
    run_log:
        Existing :class:`RunLog`. Required only for the marking / recovery
        methods (R14.3 / R14.4); :meth:`authorize` is usable without it.
    """

    def __init__(self, run_log: RunLog | None = None) -> None:
        self._run_log = run_log

    # -- R14.1 / R14.2: operation authorization ------------------------------
    @staticmethod
    def is_degraded(task_state: TaskState) -> bool:
        """Whether ``task_state`` is the degraded-running state."""
        return task_state is TaskState.DEGRADED_RUNNING

    def authorize(
        self,
        action: Action,
        *,
        task_state: TaskState,
        side_effect_level: SideEffectLevel | None = None,
    ) -> DegradedDecision:
        """Authorize ``action`` against the degraded constraints (R14.1 / R14.2).

        The constraints apply *only* while the task is in DEGRADED_RUNNING; in
        any other state the degraded guard imposes no restriction (other gates,
        e.g. the Permission_Gate, still apply independently) and the operation is
        reported as allowed. While degraded, a critical-claim modification or any
        irreversible operation is rejected.
        """
        if not self.is_degraded(task_state):
            return DegradedDecision(
                allowed=True,
                reason=(
                    f"task not in DEGRADED_RUNNING (state={task_state.value}); "
                    "degraded constraints do not apply"
                ),
            )
        # R14.1 - critical-claim modification is forbidden while degraded.
        if modifies_critical_claim(action):
            return DegradedDecision(
                allowed=False,
                reason=(
                    "DEGRADED_RUNNING forbids modifying a critical claim "
                    f"(action kind {action.kind.value}) (R14.1)"
                ),
                violation=DegradedViolation.CRITICAL_CLAIM_MODIFICATION,
            )
        # R14.2 - any irreversible operation is forbidden while degraded.
        if is_irreversible_operation(action, side_effect_level=side_effect_level):
            return DegradedDecision(
                allowed=False,
                reason=(
                    "DEGRADED_RUNNING forbids any irreversible operation "
                    f"(action kind {action.kind.value}) (R14.2)"
                ),
                violation=DegradedViolation.IRREVERSIBLE_OPERATION,
            )
        return DegradedDecision(
            allowed=True,
            reason="operation permitted under DEGRADED_RUNNING (reversible, non-claim)",
        )

    # -- R14.3: mark degraded-window outputs for re-review -------------------
    def mark_output_for_review(
        self,
        session_id: str,
        artifact: Artifact,
        *,
        task_state: TaskState,
        role_source: str = "control_plane",
        ts_ms: str | None = None,
    ) -> ReviewMark | None:
        """Mark a degraded-window Artifact as needing post-recovery re-review.

        Per R14.3 this only applies while the task is in DEGRADED_RUNNING; if the
        task is in any other state the output needs no special marking and
        ``None`` is returned. The mark is written to the Run_Log as a
        :data:`ENTRY_DEGRADED_REVIEW_PENDING` entry whose content records the
        Artifact identity and the re-review note.
        """
        if self._run_log is None:
            raise RuntimeError(
                "mark_output_for_review requires a RunLog (R14.3)"
            )
        if not self.is_degraded(task_state):
            return None
        content = json.dumps(
            {
                "artifact_id": artifact.artifact_id,
                "version": artifact.version,
                "cycle_seq": artifact.cycle_seq,
                "note": _REVIEW_NOTE,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        entry = self._run_log.record(
            session_id,
            entry_type=ENTRY_DEGRADED_REVIEW_PENDING,
            role_source=role_source,
            content=content,
            ts_ms=ts_ms,
        )
        return ReviewMark(
            session_id=session_id,
            artifact_id=artifact.artifact_id,
            version=artifact.version,
            note=_REVIEW_NOTE,
            ts_ms=entry.ts_ms,
        )

    def collect_pending_reviews(self, session_id: str) -> list[PendingReview]:
        """Return degraded-window outputs still awaiting re-review (R14.4 input).

        Reads the canonical Run_Log: every :data:`ENTRY_DEGRADED_REVIEW_PENDING`
        entry minus those whose re-review was already re-triggered
        (:data:`ENTRY_DEGRADED_REVIEW_RETRIGGERED`), keyed by
        ``(artifact_id, version)`` so an output is never re-triggered twice.
        """
        if self._run_log is None:
            raise RuntimeError(
                "collect_pending_reviews requires a RunLog (R14.4)"
            )
        pending_rows = self._run_log.query(
            session_id=session_id, entry_type=ENTRY_DEGRADED_REVIEW_PENDING
        )
        done_rows = self._run_log.query(
            session_id=session_id, entry_type=ENTRY_DEGRADED_REVIEW_RETRIGGERED
        )
        done_keys = {
            self._key(self._parse(row["content"])) for row in done_rows
        }
        seen: set[tuple[str, int]] = set()
        pending: list[PendingReview] = []
        for row in pending_rows:
            parsed = self._parse(row["content"])
            key = self._key(parsed)
            if key in done_keys or key in seen:
                continue
            seen.add(key)
            pending.append(
                PendingReview(
                    artifact_id=key[0],
                    version=key[1],
                    note=parsed.get("note", _REVIEW_NOTE),
                    marked_at=row["ts_ms"],
                )
            )
        return pending

    # -- R14.4: re-trigger Verifier on recovery ------------------------------
    def on_capability_restored(
        self,
        session_id: str,
        *,
        from_state: TaskState,
        to_state: TaskState,
        role_source: str = "control_plane",
        ts_ms: str | None = None,
    ) -> ReReviewBatch:
        """Collect the re-review list when recovering ``DEGRADED_RUNNING -> RUNNING``.

        Validates the transition against the fault state machine's legal
        ``CAPABILITY_RESTORED`` edge (R14.4). When it is a genuine recovery, the
        outputs marked during the degraded window are returned as the "needs
        re-review" list and each is recorded as re-triggered so it is never
        re-triggered again. For any other transition nothing is triggered and an
        empty batch is returned.

        This method expresses *what* the Verifier must re-review; it does not
        invoke the Verifier.
        """
        if self._run_log is None:
            raise RuntimeError(
                "on_capability_restored requires a RunLog (R14.4)"
            )
        recovery = (
            from_state is TaskState.DEGRADED_RUNNING
            and to_state is TaskState.RUNNING
            and is_legal_transition(from_state, FsmEvent.CAPABILITY_RESTORED)
        )
        if not recovery:
            return ReReviewBatch(
                triggered=False,
                session_id=session_id,
                pending=(),
                reason=(
                    f"not a DEGRADED_RUNNING->RUNNING recovery "
                    f"(from={from_state.value}, to={to_state.value}); "
                    "no re-review triggered"
                ),
            )
        pending = self.collect_pending_reviews(session_id)
        for item in pending:
            self._run_log.record(
                session_id,
                entry_type=ENTRY_DEGRADED_REVIEW_RETRIGGERED,
                role_source=role_source,
                content=json.dumps(
                    {
                        "artifact_id": item.artifact_id,
                        "version": item.version,
                        "note": item.note,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                ts_ms=ts_ms,
            )
        return ReReviewBatch(
            triggered=True,
            session_id=session_id,
            pending=tuple(pending),
            reason=(
                f"recovered DEGRADED_RUNNING->RUNNING; re-triggering Verifier "
                f"re-review for {len(pending)} marked output(s) (R14.4)"
            ),
        )

    # -- internals -----------------------------------------------------------
    @staticmethod
    def _parse(content: str | None) -> dict:
        """Parse a Run_Log mark's JSON content back to a dict (tolerant)."""
        if not content:
            return {}
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _key(parsed: dict) -> tuple[str, int]:
        """Identity key for a marked output: ``(artifact_id, version)``."""
        artifact_id = str(parsed.get("artifact_id", ""))
        try:
            version = int(parsed.get("version", 0))
        except (ValueError, TypeError):
            version = 0
        return artifact_id, version
