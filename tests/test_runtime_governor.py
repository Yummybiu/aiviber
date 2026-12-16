"""Unit tests for the Runtime Governor skeleton + heartbeat (spec task 4.3).

Covers:
* heartbeat collection structure carries all six R4.2 signals;
* the 120 s (configurable) silence window triggers a stall judgement that moves
  the task RUNNING -> SUSPECTED_STALL via the shared fault state machine;
* liveness signals (GPU change / file growth / tool log) refute a false stall;
* the governor stays independent of any concrete Provider (fake adapter
  injection; outages do not crash the control plane);
* fault grading (classify_fault) is implemented (task 4.4); recovery
  (handle_fault) is implemented (task 4.5) and delegates to RecoveryStrategy.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from dual_ai_orchestrator.common.models import TaskState
from dual_ai_orchestrator.control_plane.fault_state_machine import (
    FsmEvent,
    IllegalTransitionError,
)
from dual_ai_orchestrator.control_plane.runtime_governor import (
    DEFAULT_STALL_WINDOW_SECONDS,
    Heartbeat,
    RuntimeGovernor,
    StallCheck,
    UnknownTaskError,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
from dual_ai_orchestrator.providers.interface import ProviderHealth, Role

T0 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _running_governor(task_id: str = "t1", **kwargs) -> RuntimeGovernor:
    """A governor with one RUNNING task whose active role is the Executor."""
    gov = RuntimeGovernor(**kwargs)
    gov.register_task(task_id, now=T0)
    gov.schedule(task_id, now=T0)
    gov.set_active_role(task_id, Role.EXECUTOR, now=T0)
    return gov


# --- constant ----------------------------------------------------------------
def test_default_window_is_120_seconds():
    assert DEFAULT_STALL_WINDOW_SECONDS == 120.0
    assert RuntimeGovernor().stall_window_seconds == 120.0


def test_window_is_configurable():
    assert RuntimeGovernor(stall_window_seconds=5).stall_window_seconds == 5.0


def test_non_positive_window_rejected():
    with pytest.raises(ValueError):
        RuntimeGovernor(stall_window_seconds=0)


# --- registry ----------------------------------------------------------------
def test_unknown_task_raises():
    gov = RuntimeGovernor()
    with pytest.raises(UnknownTaskError):
        gov.collect_heartbeat("missing")


def test_double_registration_rejected():
    gov = RuntimeGovernor()
    gov.register_task("t1", now=T0)
    with pytest.raises(ValueError):
        gov.register_task("t1", now=T0)


def test_schedule_moves_pending_to_running():
    gov = RuntimeGovernor()
    gov.register_task("t1", now=T0)
    assert gov.task_state("t1") is TaskState.PENDING
    assert gov.schedule("t1", now=T0) is TaskState.RUNNING
    assert gov.task_state("t1") is TaskState.RUNNING


# --- heartbeat structure (R4.2) ---------------------------------------------
def test_heartbeat_carries_all_six_signals():
    gov = _running_governor()
    gov.record_executor_output("t1", at=T0 + timedelta(seconds=10))
    gov.record_supervisor_response("t1", at=T0 + timedelta(seconds=20))
    gov.record_tool_log_update("t1", at=T0 + timedelta(seconds=30))
    gov.record_gpu_utilization("t1", 55.0, at=T0 + timedelta(seconds=40))
    gov.record_result_file_size("t1", 1024, at=T0 + timedelta(seconds=50))

    hb = gov.collect_heartbeat("t1", now=T0 + timedelta(seconds=60))

    assert isinstance(hb, Heartbeat)
    assert hb.task_id == "t1"
    assert hb.observed_at == T0 + timedelta(seconds=60)
    assert hb.active_role is Role.EXECUTOR
    # the six R4.2 signals
    assert hb.executor_last_output_at == T0 + timedelta(seconds=10)
    assert hb.supervisor_last_response_at == T0 + timedelta(seconds=20)
    assert hb.tool_log_updated_at == T0 + timedelta(seconds=30)
    assert hb.gpu_utilization == 55.0
    assert hb.gpu_changed_at == T0 + timedelta(seconds=40)
    assert hb.result_file_bytes == 1024
    assert hb.result_file_grew_at == T0 + timedelta(seconds=50)
    assert hb.step_window_started_at == T0
    # derived
    assert hb.last_progress_at == T0 + timedelta(seconds=50)
    assert hb.silence_seconds == 10.0
    assert hb.step_elapsed_seconds == 60.0
    assert hb.stall_window_seconds == 120.0
    assert hb.is_stalled is False


def test_heartbeat_is_immutable():
    gov = _running_governor()
    hb = gov.collect_heartbeat("t1", now=T0)
    with pytest.raises(Exception):
        hb.silence_seconds = 999.0  # frozen dataclass


def test_heartbeat_is_deterministic():
    gov = _running_governor()
    gov.record_executor_output("t1", at=T0 + timedelta(seconds=5))
    now = T0 + timedelta(seconds=30)
    assert gov.collect_heartbeat("t1", now=now) == gov.collect_heartbeat("t1", now=now)


def test_active_role_last_output_tracks_role():
    gov = _running_governor()
    gov.record_executor_output("t1", at=T0 + timedelta(seconds=10))
    gov.record_supervisor_response("t1", at=T0 + timedelta(seconds=20))
    hb = gov.collect_heartbeat("t1", now=T0 + timedelta(seconds=25))
    assert hb.active_role_last_output_at == T0 + timedelta(seconds=10)

    gov.set_active_role("t1", Role.SUPERVISOR, now=T0 + timedelta(seconds=25))
    hb2 = gov.collect_heartbeat("t1", now=T0 + timedelta(seconds=30))
    assert hb2.active_role_last_output_at == T0 + timedelta(seconds=20)


# --- stall detection (R5.9 / R11.3) -----------------------------------------
def test_silence_past_window_triggers_suspected_stall():
    gov = _running_governor()
    gov.record_executor_output("t1", at=T0 + timedelta(seconds=10))

    # 121 s after the last output -> past the 120 s window.
    check = gov.check_stall("t1", now=T0 + timedelta(seconds=131))

    assert isinstance(check, StallCheck)
    assert check.heartbeat.silence_seconds == 121.0
    assert check.heartbeat.is_stalled is True
    assert check.stall_detected is True
    assert check.transitioned is True
    assert check.previous_state is TaskState.RUNNING
    assert check.state is TaskState.SUSPECTED_STALL
    assert gov.task_state("t1") is TaskState.SUSPECTED_STALL


def test_silence_within_window_does_not_stall():
    gov = _running_governor()
    gov.record_executor_output("t1", at=T0 + timedelta(seconds=10))

    check = gov.check_stall("t1", now=T0 + timedelta(seconds=120))  # exactly at window

    assert check.heartbeat.silence_seconds == 110.0
    assert check.stall_detected is False
    assert check.transitioned is False
    assert gov.task_state("t1") is TaskState.RUNNING


def test_boundary_exactly_at_window_is_not_stalled():
    gov = _running_governor(stall_window_seconds=100)
    gov.record_executor_output("t1", at=T0)
    # silence == window -> not stalled (strictly greater required)
    check = gov.check_stall("t1", now=T0 + timedelta(seconds=100))
    assert check.heartbeat.silence_seconds == 100.0
    assert check.stall_detected is False
    # one second later -> stalled
    check2 = gov.check_stall("t1", now=T0 + timedelta(seconds=101))
    assert check2.transitioned is True
    assert gov.task_state("t1") is TaskState.SUSPECTED_STALL


def test_liveness_signal_refutes_false_stall():
    """GPU activity / file growth keeps a long-running task alive (low误判)."""
    gov = _running_governor()
    gov.record_executor_output("t1", at=T0 + timedelta(seconds=10))
    # Executor silent for >120s, but GPU churned recently -> still alive.
    gov.record_gpu_utilization("t1", 90.0, at=T0 + timedelta(seconds=200))

    check = gov.check_stall("t1", now=T0 + timedelta(seconds=250))

    assert check.heartbeat.last_progress_at == T0 + timedelta(seconds=200)
    assert check.heartbeat.silence_seconds == 50.0
    assert check.stall_detected is False
    assert gov.task_state("t1") is TaskState.RUNNING


def test_unchanged_gpu_reading_is_not_progress():
    gov = _running_governor()
    gov.record_gpu_utilization("t1", 90.0, at=T0 + timedelta(seconds=10))
    # same reading later -> not counted as a change / progress
    gov.record_gpu_utilization("t1", 90.0, at=T0 + timedelta(seconds=200))
    hb = gov.collect_heartbeat("t1", now=T0 + timedelta(seconds=210))
    assert hb.gpu_changed_at == T0 + timedelta(seconds=10)


def test_shrinking_result_file_is_not_growth():
    gov = _running_governor()
    gov.record_result_file_size("t1", 1000, at=T0 + timedelta(seconds=10))
    gov.record_result_file_size("t1", 500, at=T0 + timedelta(seconds=200))
    hb = gov.collect_heartbeat("t1", now=T0 + timedelta(seconds=210))
    assert hb.result_file_grew_at == T0 + timedelta(seconds=10)
    assert hb.result_file_bytes == 500


def test_no_active_role_does_not_stall():
    gov = RuntimeGovernor()
    gov.register_task("t1", now=T0)
    gov.schedule("t1", now=T0)
    # No active role set; even after a long silence, no stall is declared.
    check = gov.check_stall("t1", now=T0 + timedelta(seconds=10_000))
    assert check.heartbeat.is_stalled is True
    assert check.stall_detected is False
    assert check.transitioned is False
    assert gov.task_state("t1") is TaskState.RUNNING


def test_check_stall_on_non_running_task_does_not_transition():
    gov = _running_governor()
    # Drive into SUSPECTED_STALL once.
    gov.check_stall("t1", now=T0 + timedelta(seconds=200))
    assert gov.task_state("t1") is TaskState.SUSPECTED_STALL
    # A second check must not attempt an illegal SUSPECTED_STALL->? edge.
    check = gov.check_stall("t1", now=T0 + timedelta(seconds=400))
    assert check.stall_detected is True
    assert check.transitioned is False
    assert check.state is TaskState.SUSPECTED_STALL


def test_stall_transition_reuses_fault_state_machine():
    """The RUNNING->SUSPECTED_STALL edge is exactly HEARTBEAT_STALL."""
    from dual_ai_orchestrator.control_plane.fault_state_machine import transition_state

    gov = _running_governor()
    check = gov.check_stall("t1", now=T0 + timedelta(seconds=200))
    assert check.state is transition_state(TaskState.RUNNING, FsmEvent.HEARTBEAT_STALL)


def test_transition_wrapper_rejects_illegal_edges():
    gov = _running_governor()
    with pytest.raises(IllegalTransitionError):
        gov.transition("t1", FsmEvent.AMBIGUOUS_RESOLVED)
    # state preserved on rejection
    assert gov.task_state("t1") is TaskState.RUNNING


# --- provider independence (R4.6 / R20.3 / R20.4) ---------------------------
def test_governor_works_with_injected_fake_adapter():
    fake = FakeProviderAdapter(name="exec-backend", available=True)
    gov = _running_governor(providers={"exec-backend": fake})
    health = gov.provider_health("exec-backend")
    assert isinstance(health, ProviderHealth)
    assert health.available is True


def test_unavailable_provider_does_not_crash_control_plane():
    fake = FakeProviderAdapter(name="down", available=False)
    gov = _running_governor()
    gov.register_provider(fake)
    # Heartbeat collection still works while the provider is down.
    hb = gov.collect_heartbeat("t1", now=T0 + timedelta(seconds=5))
    assert hb.task_id == "t1"
    assert gov.provider_health("down").available is False


def test_unknown_provider_reports_unavailable():
    gov = RuntimeGovernor()
    health = gov.provider_health("nope")
    assert health.available is False
    assert "not registered" in health.detail


# --- fault grading (task 4.4 implemented) / recovery (task 4.5 deferred) -----
def test_classify_fault_is_implemented():
    from dual_ai_orchestrator.common.models import FaultSeverity
    from dual_ai_orchestrator.control_plane.fault_classifier import (
        FaultSignal,
        FaultType,
    )

    gov = RuntimeGovernor()
    assert gov.classify_fault(FaultSignal(fault_type=FaultType.TIMEOUT)) is FaultSeverity.L0
    assert (
        gov.classify_fault(FaultSignal(fault_type=FaultType.BALANCE_EXHAUSTED))
        is FaultSeverity.L3
    )


def test_handle_fault_delegates_to_recovery_strategy():
    """handle_fault (task 4.5) classifies and returns a deterministic RecoveryOutcome."""
    from dual_ai_orchestrator.control_plane.fault_classifier import (
        FaultSignal,
        FaultType,
    )
    from dual_ai_orchestrator.control_plane.recovery_strategy import RecoveryAction

    gov = RuntimeGovernor()
    # L3 fault -> no retry, immediate escalation.
    outcome = gov.handle_fault(
        "t1", FaultSignal(fault_type=FaultType.BALANCE_EXHAUSTED)
    )
    assert outcome.action is RecoveryAction.ESCALATE
    assert outcome.requires_escalation is True
    assert outcome.retry_scheduled is False

    # Transient L1 -> backoff retry.
    retry = gov.handle_fault(
        "t1", FaultSignal(fault_type=FaultType.NETWORK_ERROR)
    )
    assert retry.action is RecoveryAction.RETRY_WITH_BACKOFF
    assert retry.retry_scheduled is True
    assert retry.backoff_seconds is not None
