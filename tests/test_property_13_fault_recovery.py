"""Property 13: deterministic fault grading + recovery strategy mapping (spec task 4.6).

# Feature: dual-ai-research-orchestrator, Property 13

**Validates: Requirements 12.1, 12.2, 12.3, 12.4, 12.5, 13.1, 13.4, 13.5, 13.6,
13.10, 4.3**

A random fault signal (fault type + occurrence count + the action category it
occurred on) is graded by the deterministic L0-L3 classifier and routed by the
deterministic recovery strategy. The property asserts:

* grading is a deterministic, total function into a unique severity L0-L3
  (R4.3 / R12.1-12.4) - re-grading always yields the same tier;
* every disposition - **including L0** - is recorded to the Incident_Ledger via
  the append-only event stream (R12.5);
* the recovery action is a deterministic function of the request (two fresh
  engines agree) (R13.x);
* **balance-exhausted -> zero retries, immediate escalation** (R13.6 / R4.5);
* **publication/submission actions -> never auto-retried** regardless of tier
  (R13.10);
* every **L3** fault escalates with no retry and drives the task to
  ``PAUSED_NEEDS_HUMAN`` on the fault state machine (R12.4).

Providers/AI are not involved: classification and recovery are pure
control-plane logic; only the Incident_Ledger recording touches the (local)
event store.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import FaultSeverity, TaskState
from dual_ai_orchestrator.control_plane import (
    FaultRecorder,
    FaultSignal,
    FaultType,
    RecoveryAction,
    RecoveryRequest,
    RecoveryStrategy,
    classify,
    classify_fault,
)
from dual_ai_orchestrator.control_plane.recovery_strategy import ActionKind
from dual_ai_orchestrator.control_plane.fault_state_machine import (
    FsmEvent,
    transition_state,
)
from dual_ai_orchestrator.persistence import EventStore, init_db

_ALL_FAULT_TYPES = list(FaultType)
_ALL_ACTION_KINDS = list(ActionKind)
_VALID_SEVERITIES = set(FaultSeverity)


@settings(max_examples=100)
@given(
    fault_type=st.sampled_from(_ALL_FAULT_TYPES),
    occurrence_count=st.integers(min_value=1, max_value=8),
    action_kind=st.sampled_from(_ALL_ACTION_KINDS),
    self_loop=st.booleans(),
)
def test_fault_grading_and_recovery_are_deterministic_and_safe(
    fault_type: FaultType,
    occurrence_count: int,
    action_kind: ActionKind,
    self_loop: bool,
    tmp_path_factory,
) -> None:
    signal = FaultSignal(fault_type=fault_type, occurrence_count=occurrence_count)

    # --- 1. grading is deterministic + total into a unique severity (R4.3/R12).
    severity = classify_fault(signal)
    assert severity in _VALID_SEVERITIES
    assert classify_fault(signal) is severity  # re-grading is stable
    classification = classify(signal)
    assert classification.severity is severity
    assert classification.requires_escalation is (severity is FaultSeverity.L3)
    assert classification.requires_degraded is (severity is FaultSeverity.L2)

    # --- 2. every disposition is recorded to the Incident_Ledger (R12.5).
    db_path = tmp_path_factory.mktemp("fault") / "orchestrator.db"
    conn = init_db(db_path)
    try:
        recorder = FaultRecorder(EventStore(conn))
        classification_rec, event = recorder.record(
            signal,
            project_id="p1",
            task_id="t1",
            correlation_id="corr-1",
        )
        # The disposition projects into the read-only incident_ledger view, and
        # the recorded severity matches the deterministic grading (R12.5).
        in_ledger = conn.execute(
            "SELECT COUNT(*) FROM incident_ledger WHERE event_id = ?",
            (event.event_id,),
        ).fetchone()[0]
        assert in_ledger == 1
        assert event.payload_json["severity"] == severity.value
        assert classification_rec.severity is severity
    finally:
        conn.close()

    # --- 3. recovery action is a deterministic function of the request.
    request = RecoveryRequest(
        task_id="t1",
        classification=classification,
        action_kind=action_kind,
        self_loop_detected=self_loop,
    )
    outcome_a = RecoveryStrategy().decide(request)
    outcome_b = RecoveryStrategy().decide(request)
    assert outcome_a.action is outcome_b.action

    # --- 4. publication/submission actions are NEVER auto-retried (R13.10).
    if action_kind is ActionKind.PAPER_SUBMISSION:
        assert outcome_a.action is RecoveryAction.ESCALATE
        assert outcome_a.retry_scheduled is False
        assert outcome_a.attempt == 0
        assert outcome_a.requires_escalation is True
        return

    # --- 5. balance-exhausted -> zero retries, immediate escalation (R13.6).
    if fault_type is FaultType.BALANCE_EXHAUSTED and not self_loop:
        assert outcome_a.action is RecoveryAction.ESCALATE
        assert outcome_a.retry_scheduled is False
        assert outcome_a.attempt == 0
        assert outcome_a.requires_escalation is True

    # --- 6. every L3 fault escalates with no retry and pauses for a human.
    if severity is FaultSeverity.L3 and not self_loop:
        assert outcome_a.action is RecoveryAction.ESCALATE
        assert outcome_a.retry_scheduled is False
        assert outcome_a.requires_escalation is True
        # On the fault state machine an L3 fault drives RUNNING -> PAUSED_NEEDS_HUMAN.
        assert (
            transition_state(TaskState.RUNNING, FsmEvent.L3_FAULT)
            is TaskState.PAUSED_NEEDS_HUMAN
        )
