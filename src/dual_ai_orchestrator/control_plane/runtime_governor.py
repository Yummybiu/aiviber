"""Runtime Governor skeleton + heartbeat collection (spec task 4.3).

The :class:`RuntimeGovernor` is the deterministic, **non-AI** core of the
control plane. Per design.md "RuntimeGovernor（运行时总管，确定性核心）" and
Requirement 4 it owns only mechanically-verifiable responsibilities: liveness
monitoring, fault identification/grading, checkpoints, anti-replay, budget
coupling, backup switching, resume and escalation triggering. **It contains no
AI calls.**

This task implements the *skeleton* and the *liveness / heartbeat* slice only:

* **Heartbeat collection (R4.2).** :class:`Heartbeat` carries the six design
  signals - Executor last output time, Supervisor last response time, tool-log
  update time, GPU-utilization change, result-file growth, and the current
  step's time window - and :meth:`RuntimeGovernor.collect_heartbeat` snapshots
  them deterministically.
* **Stall detection (R5.9 / R11.3).** When the active role (and every other
  liveness signal) produces no progress within a configurable time window
  (default :data:`DEFAULT_STALL_WINDOW_SECONDS` = 120 s), the task is moved
  ``RUNNING -> SUSPECTED_STALL`` by **reusing** the fault state machine
  (:func:`transition_state` + :data:`FsmEvent.HEARTBEAT_STALL`).

Fault grading (L0-L3, task 4.4) is implemented:
:meth:`RuntimeGovernor.classify_fault` delegates to the deterministic rule table
in :mod:`dual_ai_orchestrator.control_plane.fault_classifier`, and dispositions
are recorded to the Incident_Ledger via that module's ``FaultRecorder``. Recovery
strategy (task 4.5) is implemented too: :meth:`RuntimeGovernor.handle_fault`
classifies the fault and delegates to
:class:`~dual_ai_orchestrator.control_plane.recovery_strategy.RecoveryStrategy`,
which deterministically chooses backoff retry / circuit breaker / backup switch /
non-GPU reroute / degrade / Deadlock_Detector handoff / immediate escalation and
saves a checkpoint before any retry (R4.4).

Provider independence (R4.6 / R20.3 / R20.4): the governor depends only on the
:class:`~dual_ai_orchestrator.providers.interface.ProviderAdapter` *abstraction*
and its ``health_check`` - it never imports a Provider SDK. When a provider is
unavailable the governor still records state, reports the outage, and can
escalate.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from dual_ai_orchestrator.common.models import FaultSeverity, TaskState
from dual_ai_orchestrator.control_plane.fault_classifier import (
    FaultSignal,
    classify,
    classify_fault,
)
from dual_ai_orchestrator.control_plane.fault_state_machine import (
    FsmEvent,
    transition_state,
)
from dual_ai_orchestrator.control_plane.recovery_strategy import (
    ActionKind,
    RecoveryOutcome,
    RecoveryRequest,
    RecoveryStrategy,
)
from dual_ai_orchestrator.control_plane.provider_failover import (
    ProviderFailoverCoordinator,
    ProviderPool,
    ProviderSelection,
)
from dual_ai_orchestrator.providers.interface import (
    ProviderAdapter,
    ProviderHealth,
    Role,
)

__all__ = [
    "DEFAULT_STALL_WINDOW_SECONDS",
    "Heartbeat",
    "StallCheck",
    "RuntimeGovernor",
    "UnknownTaskError",
]

#: R5.9 default "reasonable time window" for stall detection, in seconds.
#: Exposed as a configurable constant (overridable per-:class:`RuntimeGovernor`).
DEFAULT_STALL_WINDOW_SECONDS: float = 120.0

#: Type of the injectable wall-clock used for "now" (UTC-aware).
Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    """Default clock: timezone-aware UTC now (injectable for tests)."""
    return datetime.now(timezone.utc)


class UnknownTaskError(KeyError):
    """Raised when an operation references a task that was never registered."""

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        super().__init__(f"task {task_id!r} is not registered with the RuntimeGovernor")


@dataclass(frozen=True, slots=True)
class Heartbeat:
    """A deterministic snapshot of a task's liveness signals (R4.2).

    The six design signals are carried verbatim:

    * ``executor_last_output_at`` - Executor (A) most recent output time;
    * ``supervisor_last_response_at`` - Supervisor (B) most recent response time;
    * ``tool_log_updated_at`` - most recent tool-log update;
    * ``gpu_utilization`` + ``gpu_changed_at`` - GPU utilization and when it last
      changed (the "GPU 利用率变化" signal);
    * ``result_file_bytes`` + ``result_file_grew_at`` - result-file size and when
      it last grew (the "结果文件增长" signal);
    * ``step_window_started_at`` - start of the current step's time window.

    Derived fields summarise liveness:

    * ``last_progress_at`` - the most recent of *any* progress signal (or
      ``None`` if none observed since registration);
    * ``silence_seconds`` - elapsed seconds since the last evidence of progress
      (measured from ``last_progress_at``, falling back to the step-window start
      or registration time when no signal has been seen);
    * ``is_stalled`` - whether ``silence_seconds`` exceeds ``stall_window_seconds``
      (a pure time signal; whether to *act* on it is gated on the task being
      ``RUNNING`` - see :meth:`RuntimeGovernor.check_stall`).
    """

    task_id: str
    observed_at: datetime
    active_role: Role | None
    # --- the six R4.2 signals -------------------------------------------------
    executor_last_output_at: datetime | None
    supervisor_last_response_at: datetime | None
    tool_log_updated_at: datetime | None
    gpu_utilization: float | None
    gpu_changed_at: datetime | None
    result_file_bytes: int | None
    result_file_grew_at: datetime | None
    step_window_started_at: datetime | None
    # --- derived liveness summary --------------------------------------------
    active_role_last_output_at: datetime | None
    last_progress_at: datetime | None
    silence_seconds: float
    step_elapsed_seconds: float | None
    stall_window_seconds: float
    is_stalled: bool


@dataclass(frozen=True, slots=True)
class StallCheck:
    """Outcome of a :meth:`RuntimeGovernor.check_stall` call.

    ``stall_detected`` reflects the heartbeat's verdict for an active task;
    ``transitioned`` is ``True`` only when the task was actually moved
    ``RUNNING -> SUSPECTED_STALL`` (i.e. it was ``RUNNING`` at check time).
    """

    task_id: str
    heartbeat: Heartbeat
    stall_detected: bool
    transitioned: bool
    previous_state: TaskState
    state: TaskState


@dataclass
class _TaskMonitor:
    """Mutable per-task liveness bookkeeping held by the governor."""

    task_id: str
    registered_at: datetime
    state: TaskState = TaskState.PENDING
    active_role: Role | None = None
    step_window_started_at: datetime | None = None
    executor_last_output_at: datetime | None = None
    supervisor_last_response_at: datetime | None = None
    tool_log_updated_at: datetime | None = None
    gpu_utilization: float | None = None
    gpu_changed_at: datetime | None = None
    result_file_bytes: int | None = None
    result_file_grew_at: datetime | None = None

    def progress_timestamps(self) -> list[datetime]:
        """All present progress-signal timestamps (most-recent-of = liveness)."""
        return [
            t
            for t in (
                self.executor_last_output_at,
                self.supervisor_last_response_at,
                self.tool_log_updated_at,
                self.gpu_changed_at,
                self.result_file_grew_at,
            )
            if t is not None
        ]

    def active_role_last_output_at(self) -> datetime | None:
        """The active role's own most recent output timestamp."""
        if self.active_role is Role.EXECUTOR:
            return self.executor_last_output_at
        if self.active_role is Role.SUPERVISOR:
            return self.supervisor_last_response_at
        return None


class RuntimeGovernor:
    """Deterministic runtime control core (skeleton + heartbeat slice).

    Tracks per-task liveness signals and the task's fault-state, collects
    :class:`Heartbeat` snapshots, and moves stalled tasks
    ``RUNNING -> SUSPECTED_STALL`` via the shared fault state machine.

    Parameters
    ----------
    stall_window_seconds:
        The "reasonable time window" after which an active task with no progress
        is judged stalled (R5.9). Defaults to :data:`DEFAULT_STALL_WINDOW_SECONDS`.
    clock:
        Injectable UTC-aware "now" provider (defaults to :func:`_utcnow`); tests
        pass a fixed clock or explicit timestamps.
    providers:
        Optional mapping of provider name -> :class:`ProviderAdapter`. Held only
        as the abstraction (never a Provider SDK) so the governor stays
        independent of any single backend (R4.6 / R20.3 / R20.4).
    """

    def __init__(
        self,
        *,
        stall_window_seconds: float = DEFAULT_STALL_WINDOW_SECONDS,
        clock: Clock | None = None,
        providers: dict[str, ProviderAdapter] | None = None,
        recovery_strategy: RecoveryStrategy | None = None,
    ) -> None:
        if stall_window_seconds <= 0:
            raise ValueError("stall_window_seconds must be positive")
        self.stall_window_seconds = float(stall_window_seconds)
        self._clock: Clock = clock or _utcnow
        self._monitors: dict[str, _TaskMonitor] = {}
        self._providers: dict[str, ProviderAdapter] = dict(providers or {})
        # Recovery strategy (spec task 4.5). Lazily created on first use when not
        # injected, so a bare RuntimeGovernor() still recovers deterministically.
        self._recovery_strategy = recovery_strategy
        # Per-role ordered provider pools for failover (spec task 10.3). Holds
        # only the ProviderAdapter abstraction (R20.3). The failover coordinator
        # is created lazily and reuses this governor's recovery strategy + clock.
        self._role_pools: dict[Role, ProviderPool] = {}
        self._failover_coordinator: ProviderFailoverCoordinator | None = None

    # -- task registry ---------------------------------------------------------
    def register_task(
        self,
        task_id: str,
        *,
        state: TaskState = TaskState.PENDING,
        now: datetime | None = None,
    ) -> None:
        """Begin monitoring ``task_id`` (idempotent re-registration is rejected)."""
        if task_id in self._monitors:
            raise ValueError(f"task {task_id!r} is already registered")
        self._monitors[task_id] = _TaskMonitor(
            task_id=task_id,
            registered_at=now or self._clock(),
            state=state,
        )

    def is_registered(self, task_id: str) -> bool:
        return task_id in self._monitors

    def task_state(self, task_id: str) -> TaskState:
        return self._require(task_id).state

    @property
    def task_ids(self) -> frozenset[str]:
        return frozenset(self._monitors)

    def _require(self, task_id: str) -> _TaskMonitor:
        try:
            return self._monitors[task_id]
        except KeyError:
            raise UnknownTaskError(task_id) from None

    # -- controlled state transitions (delegates to the shared FSM) -----------
    def transition(self, task_id: str, event: FsmEvent, *, now: datetime | None = None) -> TaskState:
        """Apply a fault-state-machine ``event`` to the task and persist the result.

        Thin wrapper over :func:`transition_state` so the governor is the single
        owner of each task's :class:`TaskState`. Illegal edges raise
        :class:`~dual_ai_orchestrator.control_plane.fault_state_machine.IllegalTransitionError`
        and leave the stored state unchanged.
        """
        monitor = self._require(task_id)
        new_state = transition_state(monitor.state, event)
        monitor.state = new_state
        return new_state

    def schedule(self, task_id: str, *, now: datetime | None = None) -> TaskState:
        """Move ``PENDING -> RUNNING`` and open the first step window (R11.2)."""
        at = now or self._clock()
        state = self.transition(task_id, FsmEvent.SCHEDULE, now=at)
        monitor = self._monitors[task_id]
        if monitor.step_window_started_at is None:
            monitor.step_window_started_at = at
        return state

    # -- liveness signal recording (R4.2) -------------------------------------
    def set_active_role(self, task_id: str, role: Role, *, now: datetime | None = None) -> None:
        """Mark which role is currently active and open a fresh step window."""
        monitor = self._require(task_id)
        monitor.active_role = role
        monitor.step_window_started_at = now or self._clock()

    def record_executor_output(self, task_id: str, *, at: datetime | None = None) -> None:
        """Record Executor (A) most-recent-output time."""
        self._require(task_id).executor_last_output_at = at or self._clock()

    def record_supervisor_response(self, task_id: str, *, at: datetime | None = None) -> None:
        """Record Supervisor (B) most-recent-response time."""
        self._require(task_id).supervisor_last_response_at = at or self._clock()

    def record_tool_log_update(self, task_id: str, *, at: datetime | None = None) -> None:
        """Record a tool-log update."""
        self._require(task_id).tool_log_updated_at = at or self._clock()

    def record_gpu_utilization(
        self, task_id: str, utilization: float, *, at: datetime | None = None
    ) -> None:
        """Record a GPU-utilization reading; a *change* counts as progress."""
        monitor = self._require(task_id)
        when = at or self._clock()
        if monitor.gpu_utilization is None or utilization != monitor.gpu_utilization:
            monitor.gpu_changed_at = when
        monitor.gpu_utilization = utilization

    def record_result_file_size(
        self, task_id: str, size_bytes: int, *, at: datetime | None = None
    ) -> None:
        """Record a result-file size; *growth* counts as progress."""
        monitor = self._require(task_id)
        when = at or self._clock()
        if monitor.result_file_bytes is None or size_bytes > monitor.result_file_bytes:
            monitor.result_file_grew_at = when
        monitor.result_file_bytes = size_bytes

    # -- heartbeat collection (R4.2) ------------------------------------------
    def collect_heartbeat(self, task_id: str, *, now: datetime | None = None) -> Heartbeat:
        """Snapshot ``task_id``'s liveness signals into an immutable :class:`Heartbeat`.

        Deterministic: given the same recorded signals and ``now`` it always
        returns the same heartbeat. ``silence_seconds`` is measured from the most
        recent progress signal, falling back to the step-window start or the
        registration time when nothing has been observed yet.
        """
        monitor = self._require(task_id)
        observed_at = now or self._clock()

        progress = monitor.progress_timestamps()
        last_progress_at = max(progress) if progress else None

        baseline = (
            last_progress_at
            or monitor.step_window_started_at
            or monitor.registered_at
        )
        silence_seconds = (observed_at - baseline).total_seconds()

        step_elapsed_seconds: float | None = None
        if monitor.step_window_started_at is not None:
            step_elapsed_seconds = (
                observed_at - monitor.step_window_started_at
            ).total_seconds()

        is_stalled = silence_seconds > self.stall_window_seconds

        return Heartbeat(
            task_id=task_id,
            observed_at=observed_at,
            active_role=monitor.active_role,
            executor_last_output_at=monitor.executor_last_output_at,
            supervisor_last_response_at=monitor.supervisor_last_response_at,
            tool_log_updated_at=monitor.tool_log_updated_at,
            gpu_utilization=monitor.gpu_utilization,
            gpu_changed_at=monitor.gpu_changed_at,
            result_file_bytes=monitor.result_file_bytes,
            result_file_grew_at=monitor.result_file_grew_at,
            step_window_started_at=monitor.step_window_started_at,
            active_role_last_output_at=monitor.active_role_last_output_at(),
            last_progress_at=last_progress_at,
            silence_seconds=silence_seconds,
            step_elapsed_seconds=step_elapsed_seconds,
            stall_window_seconds=self.stall_window_seconds,
            is_stalled=is_stalled,
        )

    # -- stall detection entry point (R5.9 / R11.3) ---------------------------
    def check_stall(self, task_id: str, *, now: datetime | None = None) -> StallCheck:
        """Detect a stall and, for a ``RUNNING`` task, move it to ``SUSPECTED_STALL``.

        A stall is detected when the task has an active role and no progress
        signal has been observed within ``stall_window_seconds`` (R5.9). When the
        task is ``RUNNING`` the governor reuses the fault state machine
        (``RUNNING --HEARTBEAT_STALL--> SUSPECTED_STALL``) to perform the
        transition; otherwise the stall is reported but no transition is made
        (the FSM has no stall edge out of non-``RUNNING`` states).
        """
        monitor = self._require(task_id)
        heartbeat = self.collect_heartbeat(task_id, now=now)
        previous_state = monitor.state

        stall_detected = heartbeat.is_stalled and monitor.active_role is not None

        transitioned = False
        if stall_detected and previous_state is TaskState.RUNNING:
            self.transition(task_id, FsmEvent.HEARTBEAT_STALL, now=heartbeat.observed_at)
            transitioned = True

        return StallCheck(
            task_id=task_id,
            heartbeat=heartbeat,
            stall_detected=stall_detected,
            transitioned=transitioned,
            previous_state=previous_state,
            state=monitor.state,
        )

    # -- provider independence (R4.6 / R20.3 / R20.4) -------------------------
    def register_provider(self, adapter: ProviderAdapter) -> None:
        """Hold a provider *adapter* (the abstraction only - never an SDK)."""
        self._providers[adapter.name] = adapter

    def provider_health(self, name: str) -> ProviderHealth:
        """Report a provider's availability without depending on it.

        The governor only calls the adapter's ``health_check``. A missing or
        failing provider yields an ``available=False`` snapshot rather than
        propagating - the control plane stays alive and can escalate (R4.6).
        """
        adapter = self._providers.get(name)
        if adapter is None:
            return ProviderHealth(available=False, detail=f"provider {name!r} not registered")
        try:
            return adapter.health_check()
        except Exception as exc:  # noqa: BLE001 - never let a backend crash the control plane
            return ProviderHealth(available=False, detail=f"health_check failed: {exc}")

    # -- provider failover / escalation (spec task 10.3, R4.6 / R20.4) --------
    def register_role_pool(self, role: Role, *providers: ProviderAdapter) -> ProviderPool:
        """Bind ``role`` to an ordered, primary-first provider pool (R20.1 / R20.4).

        Holds only the :class:`ProviderAdapter` abstraction - never a provider
        SDK (R20.3). The first provider is the primary; the rest are backups
        tried in order on failover. Each registered adapter is also exposed to
        :meth:`provider_health` by name. Returns the created :class:`ProviderPool`.
        """
        pool = ProviderPool.of(role, *providers)
        self._role_pools[role] = pool
        for adapter in providers:
            self._providers[adapter.name] = adapter
        return pool

    @property
    def failover_coordinator(self) -> ProviderFailoverCoordinator:
        """The deterministic failover orchestrator (spec task 10.3), created on demand.

        Reuses this governor's :attr:`recovery_strategy` (task 4.5) and escalation
        hook so failover follows the single recovery ladder rather than a second,
        divergent copy.
        """
        if self._failover_coordinator is None:
            self._failover_coordinator = ProviderFailoverCoordinator(self.recovery_strategy)
        return self._failover_coordinator

    def select_provider_for_role(
        self,
        task_id: str,
        role: Role,
        *,
        now: datetime | None = None,
    ) -> ProviderSelection:
        """Select a usable provider for ``role`` or escalate (R4.6 / R20.4).

        Delegates to the :class:`ProviderFailoverCoordinator`, which walks the
        role's registered pool following the deterministic ladder *primary
        unavailable -> finite retries -> switch to next backup -> all unavailable
        -> escalate to Human*. The control plane never imports a provider SDK and
        stays available even when every provider is down: an empty / unregistered
        role pool escalates rather than raising.
        """
        pool = self._role_pools.get(role) or ProviderPool(role=role)
        return self.failover_coordinator.select(task_id, pool, now=now)

    # -- fault grading (spec task 4.4) ----------------------------------------
    def classify_fault(self, fault: FaultSignal) -> FaultSeverity:
        """Map a :class:`FaultSignal` to its deterministic L0-L3 severity (R4.3 / R12).

        Delegates to the pure rule table in
        :mod:`dual_ai_orchestrator.control_plane.fault_classifier` so the
        single source of truth is shared. No AI, no Provider SDK - just the
        deterministic mapping. Recording a disposition to the Incident_Ledger is
        done via
        :class:`~dual_ai_orchestrator.control_plane.fault_classifier.FaultRecorder`.
        """
        return classify_fault(fault)

    @property
    def recovery_strategy(self) -> RecoveryStrategy:
        """The deterministic recovery engine (spec task 4.5), created on demand.

        Defaults to a standalone :class:`RecoveryStrategy` (placeholder
        Escalation boundary, no checkpoint saver) when none was injected, so a
        bare ``RuntimeGovernor()`` can still make recovery decisions.
        """
        if self._recovery_strategy is None:
            self._recovery_strategy = RecoveryStrategy(clock=self._clock)
        return self._recovery_strategy

    def handle_fault(
        self,
        task_id: str,
        fault: FaultSignal,
        *,
        dependency_key: str | None = None,
        action_kind: ActionKind = ActionKind.NORMAL,
        self_loop_detected: bool = False,
        now: datetime | None = None,
    ) -> RecoveryOutcome:
        """Classify ``fault`` and decide its deterministic recovery (spec task 4.5).

        Grades the signal via the shared rule table (task 4.4) and delegates to
        the :class:`~dual_ai_orchestrator.control_plane.recovery_strategy.RecoveryStrategy`
        to produce exactly one :class:`RecoveryOutcome` - backoff retry / circuit
        breaker / backup switch / non-GPU reroute / degrade / Deadlock_Detector
        handoff / immediate escalation - per Requirement 13. A checkpoint is
        saved before any retry (R4.4) by the strategy's injected saver.

        This method only *decides*; performing the side effect (issuing the
        retry, switching provider, moving the queue) and applying the task state
        transition remain the caller's responsibility.
        """
        classification = classify(fault)
        request = RecoveryRequest(
            task_id=task_id,
            classification=classification,
            dependency_key=dependency_key,
            action_kind=action_kind,
            self_loop_detected=self_loop_detected,
        )
        return self.recovery_strategy.decide(request, now=now)
