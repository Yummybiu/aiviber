"""Unit tests for the Degraded Running constraints + re-review (spec task 19.1).

Covers Requirement 14 against a real on-disk SQLite Run_Log:

* R14.1 - while DEGRADED_RUNNING, critical-claim modifications are rejected;
* R14.2 - while DEGRADED_RUNNING, any irreversible operation is rejected
  (by action kind or by the canonical IRREVERSIBLE_COSTLY side-effect tier);
* R14.3 - Artifacts produced during DEGRADED_RUNNING are marked in the Run_Log
  as needing post-recovery Verifier re-review;
* R14.4 - on DEGRADED_RUNNING -> RUNNING recovery, the marked outputs are
  returned as the "needs re-review" list and never re-triggered twice;
* the degraded constraints do not apply outside DEGRADED_RUNNING.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import (
    Artifact,
    SideEffectLevel,
    TaskState,
)
from dual_ai_orchestrator.control_plane import (
    Action,
    ActionKind,
    CRITICAL_CLAIM_ACTION_KINDS,
    DegradedRunningGuard,
    DegradedViolation,
    ENTRY_DEGRADED_REVIEW_PENDING,
    ENTRY_DEGRADED_REVIEW_RETRIGGERED,
    IRREVERSIBLE_ACTION_KINDS,
    P4_ACTIONS,
    is_irreversible_operation,
    modifies_critical_claim,
)
from dual_ai_orchestrator.persistence import EventStore, init_db
from dual_ai_orchestrator.persistence.run_log import RunLog

_NOW = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def run_log(db: sqlite3.Connection) -> RunLog:
    # Ensure EventStore-side wiring imports cleanly alongside the Run_Log.
    EventStore(db)
    return RunLog(db)


@pytest.fixture
def guard(run_log: RunLog) -> DegradedRunningGuard:
    return DegradedRunningGuard(run_log)


def _action(kind: ActionKind, **kw) -> Action:
    base = dict(action_id="act-1", project_id="p1", kind=kind, task_id="t1")
    base.update(kw)
    return Action(**base)


def _artifact(artifact_id: str = "art-1", version: int = 1, cycle_seq: int = 3) -> Artifact:
    return Artifact(
        artifact_id=artifact_id,
        version=version,
        cycle_seq=cycle_seq,
        content="draft content",
        created_at=_NOW,
    )


# --- taxonomy sanity: degraded sets project over the gate taxonomy ----------
def test_irreversible_action_kinds_are_subset_of_p4() -> None:
    assert IRREVERSIBLE_ACTION_KINDS <= P4_ACTIONS


def test_critical_claim_kinds_nonempty_and_known() -> None:
    assert CRITICAL_CLAIM_ACTION_KINDS
    assert ActionKind.MODIFY_CORE_CLAIM in CRITICAL_CLAIM_ACTION_KINDS


# --- predicates -------------------------------------------------------------
@pytest.mark.parametrize("kind", sorted(CRITICAL_CLAIM_ACTION_KINDS, key=lambda k: k.value))
def test_modifies_critical_claim_true(kind: ActionKind) -> None:
    assert modifies_critical_claim(_action(kind)) is True


def test_modifies_critical_claim_false_for_benign() -> None:
    assert modifies_critical_claim(_action(ActionKind.RUN_EXPERIMENT)) is False


@pytest.mark.parametrize("kind", sorted(IRREVERSIBLE_ACTION_KINDS, key=lambda k: k.value))
def test_is_irreversible_by_kind(kind: ActionKind) -> None:
    assert is_irreversible_operation(_action(kind)) is True


def test_is_irreversible_by_side_effect_level() -> None:
    # A benign kind becomes irreversible when its side-effect tier says so.
    act = _action(ActionKind.RUN_EXPERIMENT)
    assert is_irreversible_operation(act) is False
    assert (
        is_irreversible_operation(
            act, side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY
        )
        is True
    )


def test_reversible_levels_not_irreversible() -> None:
    act = _action(ActionKind.CREATE_OR_UPDATE_DRAFT)
    for lvl in (SideEffectLevel.PURE, SideEffectLevel.REVERSIBLE_WRITE):
        assert is_irreversible_operation(act, side_effect_level=lvl) is False


# --- R14.1 / R14.2: authorize while DEGRADED_RUNNING ------------------------
@pytest.mark.parametrize("kind", sorted(CRITICAL_CLAIM_ACTION_KINDS, key=lambda k: k.value))
def test_degraded_rejects_critical_claim(guard: DegradedRunningGuard, kind: ActionKind) -> None:
    decision = guard.authorize(_action(kind), task_state=TaskState.DEGRADED_RUNNING)
    assert decision.allowed is False
    assert decision.violation is DegradedViolation.CRITICAL_CLAIM_MODIFICATION


@pytest.mark.parametrize("kind", sorted(IRREVERSIBLE_ACTION_KINDS, key=lambda k: k.value))
def test_degraded_rejects_irreversible(guard: DegradedRunningGuard, kind: ActionKind) -> None:
    decision = guard.authorize(_action(kind), task_state=TaskState.DEGRADED_RUNNING)
    assert decision.allowed is False
    assert decision.violation is DegradedViolation.IRREVERSIBLE_OPERATION


def test_degraded_rejects_irreversible_by_level(guard: DegradedRunningGuard) -> None:
    decision = guard.authorize(
        _action(ActionKind.RUN_EXPERIMENT),
        task_state=TaskState.DEGRADED_RUNNING,
        side_effect_level=SideEffectLevel.IRREVERSIBLE_COSTLY,
    )
    assert decision.allowed is False
    assert decision.violation is DegradedViolation.IRREVERSIBLE_OPERATION


def test_degraded_allows_reversible_non_claim(guard: DegradedRunningGuard) -> None:
    decision = guard.authorize(
        _action(ActionKind.CREATE_OR_UPDATE_DRAFT),
        task_state=TaskState.DEGRADED_RUNNING,
        side_effect_level=SideEffectLevel.REVERSIBLE_WRITE,
    )
    assert decision.allowed is True
    assert decision.violation is None


@pytest.mark.parametrize(
    "state",
    [
        TaskState.RUNNING,
        TaskState.RECOVERING,
        TaskState.PENDING,
        TaskState.PAUSED_NEEDS_HUMAN,
    ],
)
def test_non_degraded_states_impose_no_constraint(
    guard: DegradedRunningGuard, state: TaskState
) -> None:
    # Even an irreversible / critical-claim action is "allowed" by *this* guard
    # outside DEGRADED_RUNNING (other gates still apply independently).
    for kind in (ActionKind.MODIFY_CORE_CLAIM, ActionKind.IRREVERSIBLE_DELETE):
        decision = guard.authorize(_action(kind), task_state=state)
        assert decision.allowed is True
        assert decision.violation is None


def test_authorize_without_run_log_is_fine() -> None:
    # authorize is a pure decision and needs no Run_Log.
    guard = DegradedRunningGuard()
    decision = guard.authorize(
        _action(ActionKind.MODIFY_CORE_CLAIM), task_state=TaskState.DEGRADED_RUNNING
    )
    assert decision.allowed is False


# --- R14.3: marking degraded-window outputs ---------------------------------
def test_mark_output_writes_pending_entry(
    guard: DegradedRunningGuard, run_log: RunLog
) -> None:
    mark = guard.mark_output_for_review(
        "sess-1", _artifact(), task_state=TaskState.DEGRADED_RUNNING
    )
    assert mark is not None
    assert mark.artifact_id == "art-1"
    assert "Verifier" in mark.note

    rows = run_log.query(session_id="sess-1", entry_type=ENTRY_DEGRADED_REVIEW_PENDING)
    assert len(rows) == 1
    assert "art-1" in rows[0]["content"]


def test_mark_output_noop_when_not_degraded(
    guard: DegradedRunningGuard, run_log: RunLog
) -> None:
    mark = guard.mark_output_for_review(
        "sess-1", _artifact(), task_state=TaskState.RUNNING
    )
    assert mark is None
    assert run_log.query(session_id="sess-1", entry_type=ENTRY_DEGRADED_REVIEW_PENDING) == []


def test_mark_output_requires_run_log() -> None:
    guard = DegradedRunningGuard()
    with pytest.raises(RuntimeError):
        guard.mark_output_for_review(
            "sess-1", _artifact(), task_state=TaskState.DEGRADED_RUNNING
        )


# --- R14.4: re-review on recovery -------------------------------------------
def test_recovery_returns_marked_outputs(guard: DegradedRunningGuard) -> None:
    guard.mark_output_for_review(
        "sess-1", _artifact("art-1", 1), task_state=TaskState.DEGRADED_RUNNING
    )
    guard.mark_output_for_review(
        "sess-1", _artifact("art-2", 4), task_state=TaskState.DEGRADED_RUNNING
    )

    batch = guard.on_capability_restored(
        "sess-1", from_state=TaskState.DEGRADED_RUNNING, to_state=TaskState.RUNNING
    )
    assert batch.triggered is True
    keys = {(p.artifact_id, p.version) for p in batch.pending}
    assert keys == {("art-1", 1), ("art-2", 4)}


def test_recovery_does_not_retrigger_twice(
    guard: DegradedRunningGuard, run_log: RunLog
) -> None:
    guard.mark_output_for_review(
        "sess-1", _artifact("art-1", 1), task_state=TaskState.DEGRADED_RUNNING
    )
    first = guard.on_capability_restored(
        "sess-1", from_state=TaskState.DEGRADED_RUNNING, to_state=TaskState.RUNNING
    )
    assert len(first.pending) == 1

    # A second recovery (without new marks) must re-trigger nothing.
    second = guard.on_capability_restored(
        "sess-1", from_state=TaskState.DEGRADED_RUNNING, to_state=TaskState.RUNNING
    )
    assert second.triggered is True
    assert second.pending == ()

    retriggered = run_log.query(
        session_id="sess-1", entry_type=ENTRY_DEGRADED_REVIEW_RETRIGGERED
    )
    assert len(retriggered) == 1


def test_new_marks_after_recovery_are_picked_up(guard: DegradedRunningGuard) -> None:
    guard.mark_output_for_review(
        "sess-1", _artifact("art-1", 1), task_state=TaskState.DEGRADED_RUNNING
    )
    guard.on_capability_restored(
        "sess-1", from_state=TaskState.DEGRADED_RUNNING, to_state=TaskState.RUNNING
    )
    # New degraded window, new output.
    guard.mark_output_for_review(
        "sess-1", _artifact("art-9", 2), task_state=TaskState.DEGRADED_RUNNING
    )
    batch = guard.on_capability_restored(
        "sess-1", from_state=TaskState.DEGRADED_RUNNING, to_state=TaskState.RUNNING
    )
    assert {(p.artifact_id, p.version) for p in batch.pending} == {("art-9", 2)}


@pytest.mark.parametrize(
    ("frm", "to"),
    [
        (TaskState.RECOVERING, TaskState.RUNNING),
        (TaskState.DEGRADED_RUNNING, TaskState.PAUSED_NEEDS_HUMAN),
        (TaskState.RUNNING, TaskState.RUNNING),
    ],
)
def test_non_recovery_transition_triggers_nothing(
    guard: DegradedRunningGuard, run_log: RunLog, frm: TaskState, to: TaskState
) -> None:
    guard.mark_output_for_review(
        "sess-1", _artifact("art-1", 1), task_state=TaskState.DEGRADED_RUNNING
    )
    batch = guard.on_capability_restored("sess-1", from_state=frm, to_state=to)
    assert batch.triggered is False
    assert batch.pending == ()
    # Nothing was marked as retriggered.
    assert run_log.query(
        session_id="sess-1", entry_type=ENTRY_DEGRADED_REVIEW_RETRIGGERED
    ) == []


def test_collect_pending_dedups_within_window(guard: DegradedRunningGuard) -> None:
    # Same artifact+version marked twice -> a single pending item.
    guard.mark_output_for_review(
        "sess-1", _artifact("art-1", 1), task_state=TaskState.DEGRADED_RUNNING
    )
    guard.mark_output_for_review(
        "sess-1", _artifact("art-1", 1), task_state=TaskState.DEGRADED_RUNNING
    )
    pending = guard.collect_pending_reviews("sess-1")
    assert len(pending) == 1
