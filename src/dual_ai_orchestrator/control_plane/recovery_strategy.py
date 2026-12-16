"""Deterministic recovery strategy (spec task 4.5).

This module is **pure deterministic control-plane logic**. It performs no AI
calls, imports no Provider SDK and makes no semantic judgement. It realises
design.md "决策 5：故障分级 L0–L3 与恢复策略判定" and Requirement 13: given a
:class:`~dual_ai_orchestrator.control_plane.fault_classifier.FaultClassification`
(produced by spec task 4.4) it maps the fault to exactly one
:class:`RecoveryAction` by a static rule table, advancing only its own
deterministic retry / circuit-breaker bookkeeping.

Strategy rules (Requirement 13, design decision 5):

* **Backoff + jitter, finite retries (R13.1 / R13.3 / R13.4).** Transient L1
  faults (network error/timeout, congestion/429, endpoint failover) are retried
  with exponential backoff + jitter, up to a finite ``max_retries``. Once the
  retry budget is exhausted the strategy stops retrying and escalates.
* **Circuit breaker (R13.2).** Each retryable failure on a *dependency* is
  recorded; when consecutive failures cross ``failure_threshold`` the breaker
  *opens* and the strategy returns :attr:`RecoveryAction.OPEN_CIRCUIT` -
  pausing calls to that dependency to avoid an avalanche - until a cooldown
  elapses (then it half-opens for a trial). A success closes it.
* **Model unavailable -> switch backup model (R13.5).** ``PROVIDER_UNAVAILABLE``
  is retried up to ``max_retries`` and then switched to a backup model
  (:attr:`RecoveryAction.SWITCH_BACKUP_MODEL`). ``MODEL_FALLBACK`` (already an L2
  "switch backup model" signal) maps straight to it.
* **GPU OOM -> tune params or reroute (R13.9).** ``GPU_INSUFFICIENT`` is first
  retried with adjusted parameters (:attr:`RecoveryAction.ADJUST_PARAMS_AND_RETRY`);
  after the retry budget is exhausted the task is rerouted to a non-GPU queue
  (:attr:`RecoveryAction.REROUTE_NON_GPU_QUEUE`).
* **Balance exhausted / key invalid -> no retry, escalate (R13.6 / R4.5).** Any
  L3 fault (balance exhausted, repeated auth failure, all backups down, ...) is
  **never retried**; it escalates immediately via the Escalation boundary and
  the task is paused for a human.
* **Publication/submission actions -> never auto-retry (R13.10).** When the
  action under recovery is a paper-submission-class action the strategy never
  schedules an automatic retry regardless of fault tier; it escalates.
* **Executor self-loop -> Deadlock_Detector (R13.7).** A detected self-loop is
  **not** mechanically retried; it is handed to the Deadlock_Detector
  (:attr:`RecoveryAction.DEFER_TO_DEADLOCK_DETECTOR`, implemented by task 18).
* **Checkpoint before retry (R4.4).** Before returning *any* retry action the
  strategy first saves a checkpoint through the injected ``checkpoint_saver``
  (reusing the task-3.1 checkpoint capability); the saved
  :class:`~dual_ai_orchestrator.common.models.CheckpointRef` is reported on the
  outcome.

**Escalation boundary.** The real ``Escalation_Gateway`` / Incident_Package
build is spec task 8. This module only depends on the small
:class:`EscalationHook` interface: when an outcome escalates, the injected hook
is invoked and its returned reference recorded. A no-op
:class:`RecordingEscalationHook` is provided as a placeholder until task 8
supplies the concrete gateway. This module never builds an Incident_Package
itself.

Performing the actual side effects (issuing the retry, switching the provider,
moving the queue, pausing the task state) is the caller's job; this module only
produces the deterministic :class:`RecoveryOutcome` describing *what* to do.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Protocol

from dual_ai_orchestrator.common.models import CheckpointRef, FaultSeverity
from dual_ai_orchestrator.control_plane.fault_classifier import (
    FaultClassification,
    FaultType,
)

__all__ = [
    "RecoveryAction",
    "ActionKind",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_FAILURE_THRESHOLD",
    "DEFAULT_COOLDOWN_SECONDS",
    "BackoffPolicy",
    "CircuitState",
    "CircuitBreaker",
    "RecoveryRequest",
    "RecoveryOutcome",
    "EscalationHook",
    "RecordingEscalationHook",
    "CheckpointSaver",
    "RecoveryStrategy",
]

#: Default finite retry budget for transient/retryable faults (R13.1).
DEFAULT_MAX_RETRIES: int = 3
#: Default consecutive-failure count at which a dependency's breaker opens (R13.2).
DEFAULT_FAILURE_THRESHOLD: int = 5
#: Default seconds an open breaker waits before half-opening for a trial.
DEFAULT_COOLDOWN_SECONDS: float = 30.0

#: Injected "save a checkpoint for this task" callable (reuses task 3.1). Returns
#: the persisted :class:`CheckpointRef`, or ``None`` if no checkpoint was made.
CheckpointSaver = Callable[[str], "CheckpointRef | None"]

Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RecoveryAction(str, Enum):
    """The deterministic recovery action a fault maps to (Requirement 13).

    Exactly one action is produced per :meth:`RecoveryStrategy.decide` call; the
    caller performs the side effect it names. These are *handling decisions*,
    not the side effects themselves.
    """

    ABSORB = "absorb"  # L0: auto-absorb, log only (R12.1)
    RETRY_WITH_BACKOFF = "retry_with_backoff"  # transient L1 retry (R13.1/13.3/13.4)
    SWITCH_BACKUP_MODEL = "switch_backup_model"  # model unavailable (R13.5/12.3)
    ADJUST_PARAMS_AND_RETRY = "adjust_params_and_retry"  # GPU OOM tune (R13.9)
    REROUTE_NON_GPU_QUEUE = "reroute_non_gpu_queue"  # GPU OOM reroute (R13.9)
    DEGRADE = "degrade"  # L2 degrade and notify (R12.3)
    OPEN_CIRCUIT = "open_circuit"  # circuit breaker open (R13.2)
    DEFER_TO_DEADLOCK_DETECTOR = "defer_to_deadlock_detector"  # self-loop (R13.7)
    ESCALATE = "escalate"  # L3 / no-retry escalate (R13.6/R4.5/R13.10)


class ActionKind(str, Enum):
    """The category of the action being recovered (gates auto-retry policy).

    ``PAPER_SUBMISSION`` marks a publication/submission-class action which, per
    R13.10, must **never** be auto-retried. ``NORMAL`` is everything else.
    """

    NORMAL = "normal"
    PAPER_SUBMISSION = "paper_submission"


# ---------------------------------------------------------------------------
# Backoff + jitter (R13.1 / R13.4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BackoffPolicy:
    """Deterministic exponential backoff with bounded jitter.

    ``delay_for(attempt, key)`` returns ``base * factor**(attempt-1)`` capped at
    ``max_delay``, plus a deterministic jitter in ``[0, jitter_ratio * capped)``
    derived from a stable hash of ``(key, attempt)`` so the same retry always
    yields the same delay (repeatable under property tests) while different
    retries spread out (anti-thundering-herd).
    """

    base_seconds: float = 1.0
    factor: float = 2.0
    max_delay_seconds: float = 60.0
    jitter_ratio: float = 0.25

    def __post_init__(self) -> None:
        if self.base_seconds <= 0:
            raise ValueError("base_seconds must be positive")
        if self.factor < 1:
            raise ValueError("factor must be >= 1")
        if self.max_delay_seconds < self.base_seconds:
            raise ValueError("max_delay_seconds must be >= base_seconds")
        if not 0 <= self.jitter_ratio < 1:
            raise ValueError("jitter_ratio must be in [0, 1)")

    def delay_for(self, attempt: int, key: str = "") -> float:
        """Return the (deterministic) backoff delay in seconds for ``attempt`` (1-based)."""
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        capped = min(self.max_delay_seconds, self.base_seconds * self.factor ** (attempt - 1))
        if self.jitter_ratio == 0:
            return capped
        fraction = _stable_unit_fraction(f"{key}:{attempt}")
        return capped + fraction * self.jitter_ratio * capped


def _stable_unit_fraction(token: str) -> float:
    """A stable float in ``[0, 1)`` derived from ``token`` (cross-run stable)."""
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    # Use the first 8 bytes as an unsigned int, scaled into [0, 1).
    value = int.from_bytes(digest[:8], "big")
    return value / 2**64


# ---------------------------------------------------------------------------
# Circuit breaker (R13.2)
# ---------------------------------------------------------------------------
class CircuitState(str, Enum):
    """The three classic circuit-breaker states."""

    CLOSED = "closed"  # calls allowed
    OPEN = "open"  # calls paused (avalanche guard)
    HALF_OPEN = "half_open"  # cooldown elapsed, one trial allowed


@dataclass
class _BreakerEntry:
    consecutive_failures: int = 0
    opened_at: datetime | None = None


@dataclass
class CircuitBreaker:
    """Per-dependency circuit breaker that pauses calls on sustained failure (R13.2).

    A dependency accumulates ``consecutive_failures`` via :meth:`record_failure`;
    crossing ``failure_threshold`` opens the breaker. While *open* (within
    ``cooldown_seconds`` of ``opened_at``) :meth:`allows_call` is ``False`` and
    :meth:`state` is ``OPEN``. After the cooldown the breaker is ``HALF_OPEN``
    and allows a single trial. :meth:`record_success` closes it and resets the
    counter.
    """

    failure_threshold: int = DEFAULT_FAILURE_THRESHOLD
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    _entries: dict[str, _BreakerEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")

    def _entry(self, key: str) -> _BreakerEntry:
        return self._entries.setdefault(key, _BreakerEntry())

    def state(self, key: str, now: datetime) -> CircuitState:
        """Return the current state of ``key``'s breaker as of ``now``."""
        entry = self._entries.get(key)
        if entry is None or entry.opened_at is None:
            return CircuitState.CLOSED
        elapsed = (now - entry.opened_at).total_seconds()
        if elapsed >= self.cooldown_seconds:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    def allows_call(self, key: str, now: datetime) -> bool:
        """Whether a call to ``key`` is currently allowed (open => not allowed)."""
        return self.state(key, now) is not CircuitState.OPEN

    def record_failure(self, key: str, now: datetime) -> CircuitState:
        """Record a failure for ``key`` and return the resulting state.

        Crossing :attr:`failure_threshold` opens the breaker (stamping
        ``opened_at`` once). A failure observed while half-open re-opens it.
        """
        entry = self._entry(key)
        entry.consecutive_failures += 1
        if entry.consecutive_failures >= self.failure_threshold:
            # (Re)open and (re)start the cooldown window from this failure.
            entry.opened_at = now
            return CircuitState.OPEN
        return self.state(key, now)

    def record_success(self, key: str, now: datetime | None = None) -> None:
        """Close ``key``'s breaker and reset its failure counter."""
        entry = self._entries.get(key)
        if entry is not None:
            entry.consecutive_failures = 0
            entry.opened_at = None

    def consecutive_failures(self, key: str) -> int:
        entry = self._entries.get(key)
        return entry.consecutive_failures if entry is not None else 0


# ---------------------------------------------------------------------------
# Escalation boundary (real gateway is spec task 8)
# ---------------------------------------------------------------------------
class EscalationHook(Protocol):
    """The minimal escalation boundary this module depends on.

    The concrete ``Escalation_Gateway`` (Incident_Package build + dedup) is spec
    task 8. The recovery strategy only needs to *signal* that a fault must be
    escalated and obtain an opaque reference. Implementations must be
    deterministic for testability.
    """

    def __call__(self, request: "RecoveryRequest", reason: str) -> str | None:
        """Signal an escalation for ``request`` and return an opaque reference."""
        ...


@dataclass
class RecordingEscalationHook:
    """A no-op :class:`EscalationHook` placeholder that records escalations.

    Stands in for the task-8 ``Escalation_Gateway``. It assigns a deterministic
    reference (``escalation-<n>``) and keeps the call log so callers/tests can
    assert escalation happened without the real gateway existing yet.
    """

    calls: list[tuple[str, str]] = field(default_factory=list)

    def __call__(self, request: "RecoveryRequest", reason: str) -> str:
        ref = f"escalation-{len(self.calls) + 1}"
        self.calls.append((request.task_id, reason))
        return ref


# ---------------------------------------------------------------------------
# Request / outcome value objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RecoveryRequest:
    """A deterministic recovery decision input.

    Attributes
    ----------
    task_id:
        The task the fault occurred on (checkpoint / escalation target).
    classification:
        The task-4.4 grading of the fault (severity + fault type).
    dependency_key:
        The dependency the fault is attributed to (provider/model/endpoint).
        Used to scope retry counting and the circuit breaker. Defaults to the
        fault type's value when omitted.
    action_kind:
        The category of action under recovery; ``PAPER_SUBMISSION`` disables
        auto-retry (R13.10).
    self_loop_detected:
        ``True`` when the Executor is observed in a self-loop; routes to the
        Deadlock_Detector instead of a mechanical retry (R13.7).
    """

    task_id: str
    classification: FaultClassification
    dependency_key: str | None = None
    action_kind: ActionKind = ActionKind.NORMAL
    self_loop_detected: bool = False

    @property
    def key(self) -> str:
        """The effective dependency key (falls back to the fault type value)."""
        return self.dependency_key or self.classification.fault_type.value


@dataclass(frozen=True, slots=True)
class RecoveryOutcome:
    """The deterministic result of a recovery decision.

    Exactly one :class:`RecoveryAction` is chosen. The boolean summaries
    (``retry_scheduled`` / ``requires_escalation`` / ``requires_deadlock_detection``
    / ``requires_degraded`` / ``circuit_open``) let callers branch without
    re-deriving the rule table. When a retry is scheduled, ``attempt`` and
    ``backoff_seconds`` describe it and ``checkpoint_saved`` / ``checkpoint_ref``
    record the mandatory pre-retry checkpoint (R4.4).
    """

    task_id: str
    dependency_key: str
    fault_type: FaultType
    severity: FaultSeverity
    action: RecoveryAction
    reason: str
    retry_scheduled: bool = False
    attempt: int = 0
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_seconds: float | None = None
    circuit_open: bool = False
    requires_escalation: bool = False
    requires_deadlock_detection: bool = False
    requires_degraded: bool = False
    checkpoint_saved: bool = False
    checkpoint_ref: CheckpointRef | None = None
    escalation_ref: str | None = None


# ---------------------------------------------------------------------------
# Strategy engine
# ---------------------------------------------------------------------------
@dataclass
class _RetryState:
    attempts: int = 0  # number of retries already scheduled for this key


class RecoveryStrategy:
    """Deterministic recovery decision engine (Requirement 13 / design decision 5).

    Holds only deterministic bookkeeping - per-dependency retry counts and a
    :class:`CircuitBreaker` - plus optional injected boundaries: a
    ``checkpoint_saver`` (task 3.1) invoked before every retry (R4.4) and an
    :class:`EscalationHook` (task 8) invoked on escalation. Both default to safe
    placeholders so the strategy is usable standalone.

    :meth:`decide` is pure with respect to its inputs and the engine's current
    bookkeeping: the same request sequence always yields the same outcomes.
    """

    def __init__(
        self,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff: BackoffPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        checkpoint_saver: CheckpointSaver | None = None,
        escalation_hook: EscalationHook | None = None,
        clock: Clock | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.max_retries = max_retries
        self.backoff = backoff or BackoffPolicy()
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self._checkpoint_saver = checkpoint_saver
        self._escalation_hook = escalation_hook or RecordingEscalationHook()
        self._clock: Clock = clock or _utcnow
        self._retries: dict[str, _RetryState] = {}

    # -- retry bookkeeping ----------------------------------------------------
    def attempts(self, key: str) -> int:
        state = self._retries.get(key)
        return state.attempts if state is not None else 0

    def record_success(self, key: str, *, now: datetime | None = None) -> None:
        """Mark a dependency healthy again: reset its retries and close the breaker."""
        self._retries.pop(key, None)
        self.circuit_breaker.record_success(key, now or self._clock())

    def reset(self) -> None:
        """Clear all retry/circuit bookkeeping (fresh start)."""
        self._retries.clear()
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=self.circuit_breaker.failure_threshold,
            cooldown_seconds=self.circuit_breaker.cooldown_seconds,
        )

    # -- decision -------------------------------------------------------------
    def decide(self, request: RecoveryRequest, *, now: datetime | None = None) -> RecoveryOutcome:
        """Map ``request`` to exactly one :class:`RecoveryOutcome` (Requirement 13).

        Precedence (highest first):

        1. publication/submission action -> never auto-retry, escalate (R13.10);
        2. Executor self-loop -> Deadlock_Detector, no mechanical retry (R13.7);
        3. L3 fault -> no retry, escalate + pause for human (R13.6 / R4.5);
        4. L0 fault -> absorb, log only (R12.1);
        5. open circuit on the dependency -> pause calls (R13.2);
        6. L2 / L1 fault-type-specific recovery (R13.5 / R13.9 / R12.3 / R13.1).
        """
        at = now or self._clock()
        cls = request.classification
        ft = cls.fault_type
        sev = cls.severity
        key = request.key

        # 1. Publication/submission actions are never auto-retried (R13.10).
        if request.action_kind is ActionKind.PAPER_SUBMISSION:
            return self._escalate(
                request,
                reason="publication/submission action: auto-retry forbidden (R13.10)",
            )

        # 2. Executor self-loop -> Deadlock_Detector, not a mechanical retry (R13.7).
        if request.self_loop_detected:
            return self._outcome(
                request,
                action=RecoveryAction.DEFER_TO_DEADLOCK_DETECTOR,
                reason="executor self-loop: handed to Deadlock_Detector (R13.7)",
                requires_deadlock_detection=True,
            )

        # 3. L3 faults never retry; escalate immediately (R13.6 / R4.5).
        if sev is FaultSeverity.L3:
            return self._escalate(
                request,
                reason=f"L3 fault {ft.value!r}: no retry, immediate escalation (R12.4/R13.6)",
            )

        # 4. L0 faults are absorbed (log only) (R12.1).
        if sev is FaultSeverity.L0:
            return self._outcome(
                request,
                action=RecoveryAction.ABSORB,
                reason=f"L0 fault {ft.value!r}: auto-absorbed, log only (R12.1)",
            )

        # 5. Circuit breaker: if already open for this dependency, pause calls (R13.2).
        if not self.circuit_breaker.allows_call(key, at):
            return self._outcome(
                request,
                action=RecoveryAction.OPEN_CIRCUIT,
                reason=f"circuit breaker open for dependency {key!r}: calls paused (R13.2)",
                circuit_open=True,
            )

        # 6a. L2: degrade-and-notify family (R12.3), with fault-type specifics.
        if sev is FaultSeverity.L2:
            return self._decide_l2(request, at)

        # 6b. L1: auto-recoverable transient faults (R13.1/13.3/13.4/13.5).
        return self._decide_l1(request, at)

    # -- L2 handling ----------------------------------------------------------
    def _decide_l2(self, request: RecoveryRequest, now: datetime) -> RecoveryOutcome:
        ft = request.classification.fault_type
        key = request.key

        if ft is FaultType.GPU_INSUFFICIENT:
            # GPU OOM: tune params and retry, then reroute to a non-GPU queue (R13.9).
            if self.attempts(key) < self.max_retries:
                return self._schedule_retry(
                    request,
                    now,
                    action=RecoveryAction.ADJUST_PARAMS_AND_RETRY,
                    reason="GPU insufficient: adjust parameters and retry (R13.9)",
                    requires_degraded=True,
                )
            return self._outcome(
                request,
                action=RecoveryAction.REROUTE_NON_GPU_QUEUE,
                reason="GPU insufficient: retry budget exhausted, reroute to non-GPU queue (R13.9)",
                requires_degraded=True,
            )

        if ft is FaultType.MODEL_FALLBACK:
            return self._outcome(
                request,
                action=RecoveryAction.SWITCH_BACKUP_MODEL,
                reason="model fallback signalled: switch to backup model (R12.3/R13.5)",
                requires_degraded=True,
            )

        # BUDGET_THRESHOLD_DEGRADED / ONLINE_SEARCH_FAILURE / other L2.
        return self._outcome(
            request,
            action=RecoveryAction.DEGRADE,
            reason=f"L2 fault {ft.value!r}: degrade and notify (R12.3)",
            requires_degraded=True,
        )

    # -- L1 handling ----------------------------------------------------------
    def _decide_l1(self, request: RecoveryRequest, now: datetime) -> RecoveryOutcome:
        ft = request.classification.fault_type
        key = request.key

        # Record the failure against the dependency's breaker; a sustained run
        # of failures opens it and pauses calls (R13.2).
        if self.circuit_breaker.record_failure(key, now) is CircuitState.OPEN:
            return self._outcome(
                request,
                action=RecoveryAction.OPEN_CIRCUIT,
                reason=(
                    f"dependency {key!r} crossed failure threshold: circuit opened, "
                    f"calls paused to avoid avalanche (R13.2)"
                ),
                circuit_open=True,
            )

        if ft is FaultType.PROVIDER_UNAVAILABLE:
            # Model/provider unavailable: finite retries, then switch backup (R13.5).
            if self.attempts(key) < self.max_retries:
                return self._schedule_retry(
                    request,
                    now,
                    action=RecoveryAction.RETRY_WITH_BACKOFF,
                    reason="provider unavailable: backoff retry before switching backup (R13.5)",
                )
            return self._outcome(
                request,
                action=RecoveryAction.SWITCH_BACKUP_MODEL,
                reason="provider unavailable: retry budget exhausted, switch to backup model (R13.5)",
            )

        # Generic transient L1 (NETWORK_ERROR / recurring TIMEOUT / 429 / ENDPOINT_FAILOVER):
        # backoff+jitter retry up to the finite budget, then escalate (R13.1/13.3/13.4).
        if self.attempts(key) < self.max_retries:
            return self._schedule_retry(
                request,
                now,
                action=RecoveryAction.RETRY_WITH_BACKOFF,
                reason=f"transient fault {ft.value!r}: backoff+jitter retry (R13.1/R13.3/R13.4)",
            )
        return self._escalate(
            request,
            reason=(
                f"transient fault {ft.value!r}: finite retry budget exhausted "
                f"({self.max_retries} retries), escalating (R4.5)"
            ),
        )

    # -- helpers --------------------------------------------------------------
    def _schedule_retry(
        self,
        request: RecoveryRequest,
        now: datetime,
        *,
        action: RecoveryAction,
        reason: str,
        requires_degraded: bool = False,
    ) -> RecoveryOutcome:
        """Save a pre-retry checkpoint (R4.4), advance the attempt and build the outcome."""
        key = request.key
        state = self._retries.setdefault(key, _RetryState())
        state.attempts += 1
        attempt = state.attempts
        backoff_seconds = self.backoff.delay_for(attempt, key)

        # R4.4: a checkpoint MUST be saved before the retry is issued.
        checkpoint_ref = self._save_checkpoint(request.task_id)

        return self._outcome(
            request,
            action=action,
            reason=reason,
            retry_scheduled=True,
            attempt=attempt,
            backoff_seconds=backoff_seconds,
            requires_degraded=requires_degraded,
            checkpoint_saved=checkpoint_ref is not None,
            checkpoint_ref=checkpoint_ref,
        )

    def _save_checkpoint(self, task_id: str) -> CheckpointRef | None:
        if self._checkpoint_saver is None:
            return None
        return self._checkpoint_saver(task_id)

    def _escalate(self, request: RecoveryRequest, *, reason: str) -> RecoveryOutcome:
        ref = self._escalation_hook(request, reason)
        return self._outcome(
            request,
            action=RecoveryAction.ESCALATE,
            reason=reason,
            requires_escalation=True,
            escalation_ref=ref,
        )

    def _outcome(
        self,
        request: RecoveryRequest,
        *,
        action: RecoveryAction,
        reason: str,
        retry_scheduled: bool = False,
        attempt: int = 0,
        backoff_seconds: float | None = None,
        circuit_open: bool = False,
        requires_escalation: bool = False,
        requires_deadlock_detection: bool = False,
        requires_degraded: bool = False,
        checkpoint_saved: bool = False,
        checkpoint_ref: CheckpointRef | None = None,
        escalation_ref: str | None = None,
    ) -> RecoveryOutcome:
        cls = request.classification
        return RecoveryOutcome(
            task_id=request.task_id,
            dependency_key=request.key,
            fault_type=cls.fault_type,
            severity=cls.severity,
            action=action,
            reason=reason,
            retry_scheduled=retry_scheduled,
            attempt=attempt,
            max_retries=self.max_retries,
            backoff_seconds=backoff_seconds,
            circuit_open=circuit_open,
            requires_escalation=requires_escalation,
            requires_deadlock_detection=requires_deadlock_detection,
            requires_degraded=requires_degraded,
            checkpoint_saved=checkpoint_saved,
            checkpoint_ref=checkpoint_ref,
            escalation_ref=escalation_ref,
        )
