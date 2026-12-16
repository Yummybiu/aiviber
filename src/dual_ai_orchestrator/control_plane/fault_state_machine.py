"""Task fault state machine - deterministic controlled transitions (spec task 4.1).

This module is **pure deterministic control-plane logic**. It performs no AI
calls, imports no Provider SDK, and has no I/O side effects. It encodes the
task fault state machine exactly as drawn in design.md
"任务故障状态机（合法迁移）" and validated by Property 14.

Design source (mermaid edges) and the requirement each edge satisfies::

    PENDING                  --SCHEDULE-->            RUNNING                   (R11.2)
    RUNNING                  --HEARTBEAT_STALL-->      SUSPECTED_STALL           (R11.3 / R5.9)
    SUSPECTED_STALL          --ENTER_RECOVERY-->       RECOVERING                (R11.4)
    RECOVERING               --RECOVERY_SUCCEEDED-->   RUNNING                   (R11.5)
    RECOVERING               --RECOVERY_DEGRADED-->    DEGRADED_RUNNING          (R11.6)
    RECOVERING               --RECOVERY_FAILED-->      PAUSED_NEEDS_HUMAN        (R11.7)
    DEGRADED_RUNNING         --CAPABILITY_RESTORED-->  RUNNING                   (R14.4)
    DEGRADED_RUNNING         --DEGRADED_WORSENED-->    PAUSED_NEEDS_HUMAN        (degrade escalation)
    RUNNING                  --L3_FAULT-->             PAUSED_NEEDS_HUMAN        (R12.4)
    RUNNING                  --AMBIGUOUS_OUTCOME-->    PAUSED_AMBIGUOUS_OUTCOME  (R11.9 / R26.6)
    PAUSED_AMBIGUOUS_OUTCOME --AMBIGUOUS_RESOLVED-->   RUNNING                   (R11.10 / R26.8)
    PAUSED_NEEDS_HUMAN       --HUMAN_RESUME-->         RUNNING                   (R11.8)

``PENDING`` is the start state (mermaid ``[*] --> PENDING``); it is reached at
task creation, not via an :class:`FsmEvent`.

Only the edges above are legal. Any other ``(state, event)`` pair is an illegal
transition: :func:`transition_state` raises :class:`IllegalTransitionError`
and :func:`try_transition` returns a rejected :class:`TransitionResult` whose
``state`` is unchanged - the state machine never silently moves on an
unexpected event.

The legal-edge data structures (:data:`LEGAL_TRANSITIONS`, :data:`LEGAL_EDGES`)
are exposed so the Property 14 test and the :class:`RuntimeGovernor` can reuse
the single source of truth rather than re-deriving it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from dual_ai_orchestrator.common.models import TaskState

__all__ = [
    "FsmEvent",
    "IllegalTransitionError",
    "TransitionResult",
    "LEGAL_TRANSITIONS",
    "LEGAL_EDGES",
    "INITIAL_STATE",
    "is_legal_transition",
    "legal_events",
    "transition_state",
    "try_transition",
]


class FsmEvent(str, Enum):
    """R11.* events that drive task fault state-machine transitions.

    Each member maps to exactly one edge in the design state diagram. The
    machine is event-driven: a transition happens only when an event is
    applied to a state for which that ``(state, event)`` edge is defined.
    """

    SCHEDULE = "SCHEDULE"  # PENDING -> RUNNING (R11.2)
    HEARTBEAT_STALL = "HEARTBEAT_STALL"  # RUNNING -> SUSPECTED_STALL (R11.3 / R5.9)
    ENTER_RECOVERY = "ENTER_RECOVERY"  # SUSPECTED_STALL -> RECOVERING (R11.4)
    RECOVERY_SUCCEEDED = "RECOVERY_SUCCEEDED"  # RECOVERING -> RUNNING (R11.5)
    RECOVERY_DEGRADED = "RECOVERY_DEGRADED"  # RECOVERING -> DEGRADED_RUNNING (R11.6)
    RECOVERY_FAILED = "RECOVERY_FAILED"  # RECOVERING -> PAUSED_NEEDS_HUMAN (R11.7)
    CAPABILITY_RESTORED = "CAPABILITY_RESTORED"  # DEGRADED_RUNNING -> RUNNING (R14.4)
    DEGRADED_WORSENED = "DEGRADED_WORSENED"  # DEGRADED_RUNNING -> PAUSED_NEEDS_HUMAN
    L3_FAULT = "L3_FAULT"  # RUNNING -> PAUSED_NEEDS_HUMAN (R12.4)
    AMBIGUOUS_OUTCOME = "AMBIGUOUS_OUTCOME"  # RUNNING -> PAUSED_AMBIGUOUS_OUTCOME (R11.9 / R26.6)
    AMBIGUOUS_RESOLVED = "AMBIGUOUS_RESOLVED"  # PAUSED_AMBIGUOUS_OUTCOME -> RUNNING (R11.10 / R26.8)
    HUMAN_RESUME = "HUMAN_RESUME"  # PAUSED_NEEDS_HUMAN -> RUNNING (R11.8)


#: Start state of every task (mermaid ``[*] --> PENDING``).
INITIAL_STATE: TaskState = TaskState.PENDING

#: The single source of truth for legal edges: ``(from_state, event) -> to_state``.
#: Every key is a legal transition; any pair absent from this mapping is illegal.
LEGAL_TRANSITIONS: dict[tuple[TaskState, FsmEvent], TaskState] = {
    (TaskState.PENDING, FsmEvent.SCHEDULE): TaskState.RUNNING,
    (TaskState.RUNNING, FsmEvent.HEARTBEAT_STALL): TaskState.SUSPECTED_STALL,
    (TaskState.SUSPECTED_STALL, FsmEvent.ENTER_RECOVERY): TaskState.RECOVERING,
    (TaskState.RECOVERING, FsmEvent.RECOVERY_SUCCEEDED): TaskState.RUNNING,
    (TaskState.RECOVERING, FsmEvent.RECOVERY_DEGRADED): TaskState.DEGRADED_RUNNING,
    (TaskState.RECOVERING, FsmEvent.RECOVERY_FAILED): TaskState.PAUSED_NEEDS_HUMAN,
    (TaskState.DEGRADED_RUNNING, FsmEvent.CAPABILITY_RESTORED): TaskState.RUNNING,
    (TaskState.DEGRADED_RUNNING, FsmEvent.DEGRADED_WORSENED): TaskState.PAUSED_NEEDS_HUMAN,
    (TaskState.RUNNING, FsmEvent.L3_FAULT): TaskState.PAUSED_NEEDS_HUMAN,
    (TaskState.RUNNING, FsmEvent.AMBIGUOUS_OUTCOME): TaskState.PAUSED_AMBIGUOUS_OUTCOME,
    (TaskState.PAUSED_AMBIGUOUS_OUTCOME, FsmEvent.AMBIGUOUS_RESOLVED): TaskState.RUNNING,
    (TaskState.PAUSED_NEEDS_HUMAN, FsmEvent.HUMAN_RESUME): TaskState.RUNNING,
}

#: Convenience projection: the set of legal ``(from_state, to_state)`` pairs.
#: Property 14 asserts every observed step is a member of this set.
LEGAL_EDGES: frozenset[tuple[TaskState, TaskState]] = frozenset(
    (from_state, to_state) for (from_state, _event), to_state in LEGAL_TRANSITIONS.items()
)


class IllegalTransitionError(ValueError):
    """Raised when an event is applied to a state with no legal edge.

    Carries the offending ``current_state`` and ``event`` so callers can log a
    precise ``STATE_TRANSITION_REJECTED``-style diagnostic without re-parsing
    the message.
    """

    def __init__(self, current_state: TaskState, event: FsmEvent) -> None:
        self.current_state = current_state
        self.event = event
        super().__init__(
            f"illegal task state transition: no legal edge from "
            f"{current_state.value!r} on event {event.value!r}"
        )


@dataclass(frozen=True, slots=True)
class TransitionResult:
    """Outcome of a non-raising transition attempt.

    ``accepted`` is ``True`` only for a legal edge; on rejection ``state``
    equals the unchanged ``current_state`` and ``reason`` explains why.
    """

    accepted: bool
    state: TaskState
    event: FsmEvent
    reason: str | None = None


def is_legal_transition(current_state: TaskState, event: FsmEvent) -> bool:
    """Return whether ``event`` defines a legal edge out of ``current_state``."""
    return (current_state, event) in LEGAL_TRANSITIONS


def legal_events(current_state: TaskState) -> frozenset[FsmEvent]:
    """Return the events that are legal from ``current_state``.

    Useful for property-test generators that want to bias toward (or
    exhaustively enumerate) valid moves from a given state.
    """
    return frozenset(
        event for (state, event) in LEGAL_TRANSITIONS if state == current_state
    )


def transition_state(current_state: TaskState, event: FsmEvent) -> TaskState:
    """Apply ``event`` to ``current_state`` and return the resulting state.

    Only legal edges (those in :data:`LEGAL_TRANSITIONS`) are permitted.

    Raises:
        IllegalTransitionError: if no legal edge exists for
            ``(current_state, event)``. The state machine does not move.
    """
    try:
        return LEGAL_TRANSITIONS[(current_state, event)]
    except KeyError:
        raise IllegalTransitionError(current_state, event) from None


def try_transition(current_state: TaskState, event: FsmEvent) -> TransitionResult:
    """Non-raising variant of :func:`transition_state`.

    Returns a :class:`TransitionResult`. On a legal edge ``accepted`` is
    ``True`` and ``state`` is the new state. On an illegal edge ``accepted`` is
    ``False`` and ``state`` is the **unchanged** ``current_state`` (the
    original state is preserved), with ``reason`` describing the rejection.
    """
    new_state = LEGAL_TRANSITIONS.get((current_state, event))
    if new_state is None:
        return TransitionResult(
            accepted=False,
            state=current_state,
            event=event,
            reason=(
                f"no legal edge from {current_state.value!r} on event {event.value!r}"
            ),
        )
    return TransitionResult(accepted=True, state=new_state, event=event)
