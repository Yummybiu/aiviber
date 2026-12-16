"""Unit tests for the deterministic recovery strategy (spec task 4.5).

Covers, against design.md decision 5 and Requirement 13:

* backoff + jitter is deterministic, bounded, monotonic-in-cap and finite (R13.1/13.4);
* circuit breaker opens on sustained failure, pauses calls, half-opens after
  cooldown and closes on success (R13.2);
* network/timeout/429 transient faults retry with backoff then escalate when the
  finite budget is exhausted (R13.1/13.3/13.4/4.5);
* provider/model unavailable retries then switches to a backup model (R13.5);
* GPU OOM tunes-and-retries then reroutes to a non-GPU queue (R13.9);
* balance exhausted / key invalid never retry and escalate immediately (R13.6/4.5);
* publication/submission actions never auto-retry (R13.10);
* Executor self-loop is handed to the Deadlock_Detector, not retried (R13.7);
* a checkpoint is saved before every retry (R4.4);
* L0 faults are absorbed; exactly one action is produced per decision.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from dual_ai_orchestrator.common.models import CheckpointRef, FaultSeverity
from dual_ai_orchestrator.control_plane.fault_classifier import (
    FaultSignal,
    FaultType,
    classify,
)
from dual_ai_orchestrator.control_plane.recovery_strategy import (
    ActionKind,
    BackoffPolicy,
    CircuitBreaker,
    CircuitState,
    RecordingEscalationHook,
    RecoveryAction,
    RecoveryRequest,
    RecoveryStrategy,
)

T0 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _request(
    fault_type: FaultType,
    *,
    task_id: str = "task-1",
    occurrence_count: int = 1,
    dependency_key: str | None = "provider-a",
    action_kind: ActionKind = ActionKind.NORMAL,
    self_loop_detected: bool = False,
) -> RecoveryRequest:
    classification = classify(
        FaultSignal(fault_type=fault_type, occurrence_count=occurrence_count)
    )
    return RecoveryRequest(
        task_id=task_id,
        classification=classification,
        dependency_key=dependency_key,
        action_kind=action_kind,
        self_loop_detected=self_loop_detected,
    )


class _RecordingSaver:
    """Test checkpoint saver standing in for the task-3.1 capability."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, task_id: str) -> CheckpointRef:
        self.calls.append(task_id)
        return CheckpointRef(
            checkpoint_id=f"ckpt-{len(self.calls)}",
            session_id="sess-1",
            cycle_seq=len(self.calls),
        )


# --- BackoffPolicy -----------------------------------------------------------
def test_backoff_is_deterministic_and_bounded() -> None:
    policy = BackoffPolicy(base_seconds=1.0, factor=2.0, max_delay_seconds=60.0, jitter_ratio=0.25)
    # deterministic: same (attempt, key) -> same delay.
    assert policy.delay_for(3, "k") == policy.delay_for(3, "k")
    # bounded by [capped, capped*(1+jitter)).
    for attempt in range(1, 8):
        capped = min(60.0, 1.0 * 2.0 ** (attempt - 1))
        delay = policy.delay_for(attempt, "k")
        assert capped <= delay < capped * 1.25 + 1e-9


def test_backoff_zero_jitter_is_pure_exponential() -> None:
    policy = BackoffPolicy(base_seconds=2.0, factor=3.0, max_delay_seconds=1000.0, jitter_ratio=0.0)
    assert policy.delay_for(1, "k") == 2.0
    assert policy.delay_for(2, "k") == 6.0
    assert policy.delay_for(3, "k") == 18.0


def test_backoff_rejects_invalid_attempt() -> None:
    with pytest.raises(ValueError):
        BackoffPolicy().delay_for(0)


# --- CircuitBreaker ----------------------------------------------------------
def test_circuit_opens_after_threshold_then_pauses_calls() -> None:
    breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0)
    assert breaker.state("dep", T0) is CircuitState.CLOSED
    assert breaker.record_failure("dep", T0) is CircuitState.CLOSED
    assert breaker.record_failure("dep", T0) is CircuitState.CLOSED
    assert breaker.record_failure("dep", T0) is CircuitState.OPEN
    assert breaker.allows_call("dep", T0) is False


def test_circuit_half_opens_after_cooldown_and_closes_on_success() -> None:
    breaker = CircuitBreaker(failure_threshold=1, cooldown_seconds=30.0)
    breaker.record_failure("dep", T0)
    assert breaker.state("dep", T0) is CircuitState.OPEN
    later = T0 + timedelta(seconds=31)
    assert breaker.state("dep", later) is CircuitState.HALF_OPEN
    assert breaker.allows_call("dep", later) is True
    breaker.record_success("dep", later)
    assert breaker.state("dep", later) is CircuitState.CLOSED
    assert breaker.consecutive_failures("dep") == 0


# --- L0 absorb ---------------------------------------------------------------
def test_l0_transient_is_absorbed() -> None:
    strategy = RecoveryStrategy(clock=lambda: T0)
    outcome = strategy.decide(_request(FaultType.TIMEOUT, occurrence_count=1))
    assert outcome.severity is FaultSeverity.L0
    assert outcome.action is RecoveryAction.ABSORB
    assert outcome.retry_scheduled is False
    assert outcome.requires_escalation is False


# --- Transient L1 retry then escalate (R13.1/13.3/13.4/4.5) ------------------
def test_transient_retries_with_backoff_then_escalates() -> None:
    saver = _RecordingSaver()
    strategy = RecoveryStrategy(max_retries=3, checkpoint_saver=saver, clock=lambda: T0)
    req = _request(FaultType.NETWORK_ERROR)

    for expected_attempt in (1, 2, 3):
        outcome = strategy.decide(req)
        assert outcome.action is RecoveryAction.RETRY_WITH_BACKOFF
        assert outcome.retry_scheduled is True
        assert outcome.attempt == expected_attempt
        assert outcome.backoff_seconds is not None and outcome.backoff_seconds > 0
        # R4.4: checkpoint saved before each retry.
        assert outcome.checkpoint_saved is True
        assert outcome.checkpoint_ref is not None

    # budget exhausted -> escalate, no further retry.
    final = strategy.decide(req)
    assert final.action is RecoveryAction.ESCALATE
    assert final.requires_escalation is True
    assert final.retry_scheduled is False
    assert saver.calls == ["task-1", "task-1", "task-1"]  # one per retry only


def test_checkpoint_saved_before_retry_records_ref() -> None:
    saver = _RecordingSaver()
    strategy = RecoveryStrategy(checkpoint_saver=saver, clock=lambda: T0)
    outcome = strategy.decide(_request(FaultType.TIMEOUT, occurrence_count=2))  # recurring -> L1
    assert outcome.action is RecoveryAction.RETRY_WITH_BACKOFF
    assert outcome.checkpoint_saved is True
    assert saver.calls == ["task-1"]


# --- Provider/model unavailable: retry then switch backup (R13.5) ------------
def test_provider_unavailable_retries_then_switches_backup() -> None:
    strategy = RecoveryStrategy(max_retries=2, clock=lambda: T0)
    req = _request(FaultType.PROVIDER_UNAVAILABLE)

    assert strategy.decide(req).action is RecoveryAction.RETRY_WITH_BACKOFF
    assert strategy.decide(req).action is RecoveryAction.RETRY_WITH_BACKOFF
    switched = strategy.decide(req)
    assert switched.action is RecoveryAction.SWITCH_BACKUP_MODEL
    assert switched.retry_scheduled is False


def test_model_fallback_switches_backup_model() -> None:
    strategy = RecoveryStrategy(clock=lambda: T0)
    outcome = strategy.decide(_request(FaultType.MODEL_FALLBACK))
    assert outcome.severity is FaultSeverity.L2
    assert outcome.action is RecoveryAction.SWITCH_BACKUP_MODEL
    assert outcome.requires_degraded is True


# --- GPU OOM: tune-and-retry then reroute (R13.9) ----------------------------
def test_gpu_insufficient_tunes_then_reroutes() -> None:
    saver = _RecordingSaver()
    strategy = RecoveryStrategy(max_retries=2, checkpoint_saver=saver, clock=lambda: T0)
    req = _request(FaultType.GPU_INSUFFICIENT)

    first = strategy.decide(req)
    assert first.action is RecoveryAction.ADJUST_PARAMS_AND_RETRY
    assert first.retry_scheduled is True and first.checkpoint_saved is True
    second = strategy.decide(req)
    assert second.action is RecoveryAction.ADJUST_PARAMS_AND_RETRY

    rerouted = strategy.decide(req)
    assert rerouted.action is RecoveryAction.REROUTE_NON_GPU_QUEUE
    assert rerouted.retry_scheduled is False
    assert rerouted.requires_degraded is True


# --- Generic L2 degrade ------------------------------------------------------
@pytest.mark.parametrize(
    "ft",
    [FaultType.BUDGET_THRESHOLD_DEGRADED, FaultType.ONLINE_SEARCH_FAILURE],
)
def test_other_l2_faults_degrade(ft: FaultType) -> None:
    strategy = RecoveryStrategy(clock=lambda: T0)
    outcome = strategy.decide(_request(ft))
    assert outcome.action is RecoveryAction.DEGRADE
    assert outcome.requires_degraded is True


# --- L3: balance exhausted / auth failure -> escalate, no retry (R13.6/4.5) --
@pytest.mark.parametrize(
    "ft",
    [
        FaultType.BALANCE_EXHAUSTED,
        FaultType.AUTH_FAILURE,
        FaultType.ALL_BACKUPS_UNAVAILABLE,
    ],
)
def test_l3_faults_escalate_without_retry(ft: FaultType) -> None:
    hook = RecordingEscalationHook()
    strategy = RecoveryStrategy(escalation_hook=hook, clock=lambda: T0)
    outcome = strategy.decide(_request(ft))
    assert outcome.action is RecoveryAction.ESCALATE
    assert outcome.requires_escalation is True
    assert outcome.retry_scheduled is False
    assert outcome.escalation_ref is not None
    assert len(hook.calls) == 1


def test_l3_never_retries_even_on_repeat() -> None:
    saver = _RecordingSaver()
    strategy = RecoveryStrategy(checkpoint_saver=saver, clock=lambda: T0)
    req = _request(FaultType.BALANCE_EXHAUSTED)
    for _ in range(5):
        assert strategy.decide(req).action is RecoveryAction.ESCALATE
    assert saver.calls == []  # never checkpoints for a non-retry escalation


# --- Publication/submission never auto-retries (R13.10) ----------------------
def test_paper_submission_never_auto_retries() -> None:
    saver = _RecordingSaver()
    strategy = RecoveryStrategy(checkpoint_saver=saver, clock=lambda: T0)
    # Even a transient fault that would normally retry must escalate instead.
    outcome = strategy.decide(
        _request(FaultType.NETWORK_ERROR, action_kind=ActionKind.PAPER_SUBMISSION)
    )
    assert outcome.action is RecoveryAction.ESCALATE
    assert outcome.retry_scheduled is False
    assert saver.calls == []


# --- Executor self-loop -> Deadlock_Detector (R13.7) -------------------------
def test_self_loop_handed_to_deadlock_detector() -> None:
    saver = _RecordingSaver()
    strategy = RecoveryStrategy(checkpoint_saver=saver, clock=lambda: T0)
    outcome = strategy.decide(
        _request(FaultType.NETWORK_ERROR, self_loop_detected=True)
    )
    assert outcome.action is RecoveryAction.DEFER_TO_DEADLOCK_DETECTOR
    assert outcome.requires_deadlock_detection is True
    assert outcome.retry_scheduled is False
    assert saver.calls == []  # no mechanical retry, so no pre-retry checkpoint


# --- Circuit breaker integration into the strategy (R13.2) -------------------
def test_strategy_opens_circuit_on_sustained_l1_failures() -> None:
    breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0)
    strategy = RecoveryStrategy(
        max_retries=10, circuit_breaker=breaker, clock=lambda: T0
    )
    req = _request(FaultType.NETWORK_ERROR, dependency_key="dep-x")

    # First failure: still closed -> retry.
    assert strategy.decide(req).action is RecoveryAction.RETRY_WITH_BACKOFF
    # Second failure crosses threshold -> circuit opens, calls paused.
    opened = strategy.decide(req)
    assert opened.action is RecoveryAction.OPEN_CIRCUIT
    assert opened.circuit_open is True
    # While open, further decisions keep pausing (no avalanche).
    assert strategy.decide(req).action is RecoveryAction.OPEN_CIRCUIT


def test_record_success_resets_retry_and_circuit() -> None:
    strategy = RecoveryStrategy(max_retries=3, clock=lambda: T0)
    req = _request(FaultType.NETWORK_ERROR, dependency_key="dep-y")
    strategy.decide(req)
    strategy.decide(req)
    assert strategy.attempts("dep-y") == 2
    strategy.record_success("dep-y")
    assert strategy.attempts("dep-y") == 0
    # After reset, retrying starts at attempt 1 again.
    assert strategy.decide(req).attempt == 1


# --- exactly one action; outcome echoes the classification ------------------
def test_outcome_echoes_classification_fields() -> None:
    strategy = RecoveryStrategy(clock=lambda: T0)
    outcome = strategy.decide(_request(FaultType.GPU_INSUFFICIENT, dependency_key="gpu"))
    assert outcome.task_id == "task-1"
    assert outcome.dependency_key == "gpu"
    assert outcome.fault_type is FaultType.GPU_INSUFFICIENT
    assert outcome.severity is FaultSeverity.L2
    assert isinstance(outcome.action, RecoveryAction)


def test_dependency_key_defaults_to_fault_type() -> None:
    strategy = RecoveryStrategy(clock=lambda: T0)
    req = _request(FaultType.NETWORK_ERROR, dependency_key=None)
    outcome = strategy.decide(req)
    assert outcome.dependency_key == FaultType.NETWORK_ERROR.value
