"""Property 14: task fault state machine only moves along allowed edges (spec task 4.2).

# Feature: dual-ai-research-orchestrator, Property 14

**Validates: Requirements 11.1, 11.2, 11.3, 11.4, 11.5, 11.6, 11.7, 11.8, 11.9,
11.10, 5.9**

A random sequence of :class:`FsmEvent` values is applied to the deterministic
task fault state machine starting at :data:`INITIAL_STATE` (``PENDING``). The
property asserts, at every step, that:

* an *accepted* transition lands on a value drawn from the legal edge set
  (:data:`LEGAL_EDGES`) and matches the single source of truth
  (:data:`LEGAL_TRANSITIONS`), with a valid :class:`TaskState` target;
* a *rejected* (illegal) event leaves the state **unchanged** - the machine
  never silently moves on an unexpected event - and the raising API
  (:func:`transition_state`) raises :class:`IllegalTransitionError`;
* legality of every observed step is consistent with :func:`is_legal_transition`.

Provider calls / AI judgement are irrelevant here: the state machine is pure
control-plane logic with no Provider SDK or semantic input.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import TaskState
from dual_ai_orchestrator.control_plane.fault_state_machine import (
    INITIAL_STATE,
    LEGAL_EDGES,
    LEGAL_TRANSITIONS,
    FsmEvent,
    IllegalTransitionError,
    is_legal_transition,
    transition_state,
    try_transition,
)

_ALL_EVENTS = list(FsmEvent)
_ALL_STATES = set(TaskState)


@settings(max_examples=100)
@given(events=st.lists(st.sampled_from(_ALL_EVENTS), max_size=40))
def test_state_machine_only_follows_allowed_edges(events: list[FsmEvent]) -> None:
    state = INITIAL_STATE
    for event in events:
        legal = is_legal_transition(state, event)
        result = try_transition(state, event)

        if legal:
            # Accepted: target is a valid state, the edge is a member of the
            # allowed edge set, and it equals the single source of truth.
            assert result.accepted is True
            assert isinstance(result.state, TaskState)
            assert result.state in _ALL_STATES
            assert (state, result.state) in LEGAL_EDGES
            assert result.state == LEGAL_TRANSITIONS[(state, event)]
            # The raising API agrees with the non-raising one.
            assert transition_state(state, event) == result.state
            state = result.state
        else:
            # Rejected: the machine does not move and the raising API rejects.
            assert result.accepted is False
            assert result.state == state
            with pytest.raises(IllegalTransitionError):
                transition_state(state, event)
            # state is unchanged for the next iteration.


@settings(max_examples=100)
@given(state=st.sampled_from(sorted(_ALL_STATES, key=lambda s: s.value)))
def test_every_accepted_step_from_any_state_is_a_legal_edge(state: TaskState) -> None:
    # Exhaustively probe every event from an arbitrary reachable state value:
    # exactly the events in LEGAL_TRANSITIONS for this state are accepted, and
    # every other event is rejected with the state preserved.
    for event in _ALL_EVENTS:
        result = try_transition(state, event)
        if (state, event) in LEGAL_TRANSITIONS:
            assert result.accepted is True
            assert (state, result.state) in LEGAL_EDGES
        else:
            assert result.accepted is False
            assert result.state == state
