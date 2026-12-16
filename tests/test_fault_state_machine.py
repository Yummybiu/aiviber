"""Unit tests for the task fault state machine (spec task 4.1).

Covers representative legal transitions for every one of the 7 ``TaskState``
values, the full set of design-diagram edges, and that illegal transitions are
rejected while preserving the original state. Property 14 (Hypothesis) is a
separate task (4.2) and is not implemented here.
"""

from __future__ import annotations

import pytest

from dual_ai_orchestrator.common.models import TaskState
from dual_ai_orchestrator.control_plane.fault_state_machine import (
    INITIAL_STATE,
    LEGAL_EDGES,
    LEGAL_TRANSITIONS,
    FsmEvent,
    IllegalTransitionError,
    TransitionResult,
    is_legal_transition,
    legal_events,
    transition_state,
    try_transition,
)

# The 12 edges drawn in design.md "任务故障状态机（合法迁移）", as
# (from_state, event, expected_to_state). This list is the test's independent
# transcription of the design diagram (NOT imported from the module) so a
# regression in LEGAL_TRANSITIONS is caught.
DESIGN_EDGES: list[tuple[TaskState, FsmEvent, TaskState]] = [
    (TaskState.PENDING, FsmEvent.SCHEDULE, TaskState.RUNNING),
    (TaskState.RUNNING, FsmEvent.HEARTBEAT_STALL, TaskState.SUSPECTED_STALL),
    (TaskState.SUSPECTED_STALL, FsmEvent.ENTER_RECOVERY, TaskState.RECOVERING),
    (TaskState.RECOVERING, FsmEvent.RECOVERY_SUCCEEDED, TaskState.RUNNING),
    (TaskState.RECOVERING, FsmEvent.RECOVERY_DEGRADED, TaskState.DEGRADED_RUNNING),
    (TaskState.RECOVERING, FsmEvent.RECOVERY_FAILED, TaskState.PAUSED_NEEDS_HUMAN),
    (TaskState.DEGRADED_RUNNING, FsmEvent.CAPABILITY_RESTORED, TaskState.RUNNING),
    (TaskState.DEGRADED_RUNNING, FsmEvent.DEGRADED_WORSENED, TaskState.PAUSED_NEEDS_HUMAN),
    (TaskState.RUNNING, FsmEvent.L3_FAULT, TaskState.PAUSED_NEEDS_HUMAN),
    (TaskState.RUNNING, FsmEvent.AMBIGUOUS_OUTCOME, TaskState.PAUSED_AMBIGUOUS_OUTCOME),
    (TaskState.PAUSED_AMBIGUOUS_OUTCOME, FsmEvent.AMBIGUOUS_RESOLVED, TaskState.RUNNING),
    (TaskState.PAUSED_NEEDS_HUMAN, FsmEvent.HUMAN_RESUME, TaskState.RUNNING),
]


# --- Legal transitions -------------------------------------------------------
@pytest.mark.parametrize("current,event,expected", DESIGN_EDGES)
def test_legal_transition_returns_expected_state(current, event, expected):
    assert transition_state(current, event) == expected
    assert is_legal_transition(current, event) is True

    result = try_transition(current, event)
    assert result == TransitionResult(accepted=True, state=expected, event=event)


def test_table_matches_design_diagram_exactly():
    """LEGAL_TRANSITIONS must equal the design diagram - no missing/extra edges."""
    expected = {(c, e): t for c, e, t in DESIGN_EDGES}
    assert LEGAL_TRANSITIONS == expected


def test_legal_edges_projection_is_consistent():
    assert LEGAL_EDGES == frozenset((c, t) for c, _e, t in DESIGN_EDGES)


def test_all_seven_states_are_covered():
    """Every TaskState participates as a source and/or target of a legal edge."""
    sources = {c for c, _e, _t in DESIGN_EDGES}
    targets = {t for _c, _e, t in DESIGN_EDGES}
    involved = sources | targets
    assert involved == set(TaskState), "all 7 TaskState values must appear in the FSM"
    # Each state must be reachable (a target) or be the initial state.
    for state in TaskState:
        assert state in targets or state is INITIAL_STATE


def test_initial_state_is_pending():
    assert INITIAL_STATE is TaskState.PENDING


def test_ambiguous_outcome_round_trip():
    """R11.9/R11.10: RUNNING -> PAUSED_AMBIGUOUS_OUTCOME -> RUNNING."""
    paused = transition_state(TaskState.RUNNING, FsmEvent.AMBIGUOUS_OUTCOME)
    assert paused is TaskState.PAUSED_AMBIGUOUS_OUTCOME
    assert transition_state(paused, FsmEvent.AMBIGUOUS_RESOLVED) is TaskState.RUNNING


def test_recovering_branches():
    """R11.5/R11.6/R11.7: RECOVERING fans out to three distinct states."""
    assert transition_state(TaskState.RECOVERING, FsmEvent.RECOVERY_SUCCEEDED) is TaskState.RUNNING
    assert (
        transition_state(TaskState.RECOVERING, FsmEvent.RECOVERY_DEGRADED)
        is TaskState.DEGRADED_RUNNING
    )
    assert (
        transition_state(TaskState.RECOVERING, FsmEvent.RECOVERY_FAILED)
        is TaskState.PAUSED_NEEDS_HUMAN
    )


def test_legal_events_helper():
    assert legal_events(TaskState.RECOVERING) == frozenset(
        {FsmEvent.RECOVERY_SUCCEEDED, FsmEvent.RECOVERY_DEGRADED, FsmEvent.RECOVERY_FAILED}
    )
    assert legal_events(TaskState.PENDING) == frozenset({FsmEvent.SCHEDULE})


# --- Illegal transitions are rejected, state preserved -----------------------
ILLEGAL_CASES: list[tuple[TaskState, FsmEvent]] = [
    # Terminal-ish / paused states cannot be scheduled or stalled.
    (TaskState.PENDING, FsmEvent.HEARTBEAT_STALL),
    (TaskState.PENDING, FsmEvent.RECOVERY_SUCCEEDED),
    # PENDING cannot jump straight to ambiguous outcome.
    (TaskState.PENDING, FsmEvent.AMBIGUOUS_OUTCOME),
    # SUSPECTED_STALL only goes to RECOVERING; cannot self-resume.
    (TaskState.SUSPECTED_STALL, FsmEvent.SCHEDULE),
    (TaskState.SUSPECTED_STALL, FsmEvent.RECOVERY_SUCCEEDED),
    # A paused-needs-human task must not auto-resolve via an ambiguous-resolve.
    (TaskState.PAUSED_NEEDS_HUMAN, FsmEvent.AMBIGUOUS_RESOLVED),
    (TaskState.PAUSED_NEEDS_HUMAN, FsmEvent.SCHEDULE),
    # Ambiguous-outcome must NOT be auto-replayed via a human-resume of a
    # different pause kind, nor re-stalled.
    (TaskState.PAUSED_AMBIGUOUS_OUTCOME, FsmEvent.HUMAN_RESUME),
    (TaskState.PAUSED_AMBIGUOUS_OUTCOME, FsmEvent.HEARTBEAT_STALL),
    # DEGRADED_RUNNING cannot directly enter recovery success without restore.
    (TaskState.DEGRADED_RUNNING, FsmEvent.RECOVERY_SUCCEEDED),
    # RUNNING cannot enter recovery without first being suspected/stalled.
    (TaskState.RUNNING, FsmEvent.ENTER_RECOVERY),
    (TaskState.RUNNING, FsmEvent.AMBIGUOUS_RESOLVED),
]


@pytest.mark.parametrize("current,event", ILLEGAL_CASES)
def test_illegal_transition_raises(current, event):
    assert is_legal_transition(current, event) is False
    with pytest.raises(IllegalTransitionError) as exc_info:
        transition_state(current, event)
    assert exc_info.value.current_state is current
    assert exc_info.value.event is event


@pytest.mark.parametrize("current,event", ILLEGAL_CASES)
def test_illegal_try_transition_preserves_state(current, event):
    result = try_transition(current, event)
    assert result.accepted is False
    assert result.state is current  # original state preserved
    assert result.reason is not None


def test_every_non_legal_pair_is_rejected():
    """Exhaustive: any (state, event) absent from the table is rejected."""
    for state in TaskState:
        for event in FsmEvent:
            legal = (state, event) in LEGAL_TRANSITIONS
            assert is_legal_transition(state, event) is legal
            result = try_transition(state, event)
            assert result.accepted is legal
            if not legal:
                assert result.state is state
                with pytest.raises(IllegalTransitionError):
                    transition_state(state, event)
