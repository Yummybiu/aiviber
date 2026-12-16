"""Budget Reservation lifecycle (spec task 6.1, Req 27 / R17.10).

The :class:`CostSentinel` is the deterministic, **non-AI** control-plane core
that turns "after-the-fact accounting" into "**reserve-before-spend**": before
any billable model call is dispatched, a :class:`BudgetReservation` is created
and validated against the project's ``hard_budget``. This is the load-bearing
defence behind the core invariant (R27.2)::

    committed_cost + reserved_cost <= hard_budget   (always holds)

Design mapping (design.md "子系统 3：预算预留" + the ``CostSentinel`` reserve /
commit / release / mark_failed sketch):

* :meth:`reserve` (R27.1 / R27.2 / R27.3 / R27.4) - inside a **single SQLite
  transaction** (``BEGIN IMMEDIATE`` for serialization) it reads the current
  ``committed + reserved`` total, validates that admitting the new reservation
  would not cross ``hard_budget``, and only then inserts the ``reserved`` row.
  Any reservation that would breach the cap is **rejected** and the
  corresponding model call is *not* admitted; once the cap is reached no new
  reservation may be created at all. Emits ``MODEL_CALL_RESERVED``.
* :meth:`commit` (R27.5) - a completed call is settled at its ``actual_cost``:
  the cost moves into ``committed`` and the reservation's excess (estimate minus
  actual) is released back to the budget. Emits ``MODEL_CALL_SETTLED``.
* :meth:`release` (R27.6) - a call that never happened / was aborted releases
  its **whole** reserved amount (``status = released``). Emits
  ``MODEL_CALL_SETTLED``.
* :meth:`mark_failed` (R27.7) - a settlement that errors out appends a
  settlement-exception record (``status = failed``) and the cost is **never
  silently dropped**: a failed reservation keeps consuming budget (at its
  ``actual_cost`` if known, otherwise its ``estimated_upper_bound``). Emits
  ``MODEL_CALL_SETTLED``.

Persistence is **reused, not rebuilt**: this module writes only to the existing
``budget_reservations`` table and appends every reservation event through the
existing :class:`~dual_ai_orchestrator.persistence.event_store.EventStore`. The
row mutation and its event are written inside the *same* transaction via
:meth:`EventStore.append_in_tx`, so neither can survive without the other
(R33.7 consistency); on any failure the whole transaction rolls back.

Event mapping (R27.8): ``reserve`` emits ``MODEL_CALL_RESERVED``; ``commit`` /
``release`` / ``mark_failed`` all emit ``MODEL_CALL_SETTLED`` carrying a
``settlement`` discriminator (``committed`` / ``released`` / ``failed``) in the
payload. Both event types project into the read-only ``cost_ledger`` view, so
every reserve/commit/release/failed transition is traceable in the Cost_Ledger.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Protocol, runtime_checkable

from dual_ai_orchestrator.common.models import (
    Budget,
    BudgetReservation,
    Event,
    EventType,
    Task,
)
from dual_ai_orchestrator.persistence.event_store import EventStore, _text_to_dt

__all__ = [
    "BudgetExceededError",
    "BudgetHardStopError",
    "ReservationNotFoundError",
    "ReservationStateError",
    "BudgetTotals",
    "BudgetLimitType",
    "BudgetActionLevel",
    "BudgetAction",
    "BudgetDispositionSink",
    "RecordingBudgetDispositionSink",
    "TaskValueClass",
    "RoutingTargetKind",
    "RoutingPolicy",
    "RoutingTarget",
    "DEFAULT_ROUTING_POLICY",
    "WARNING_RATIO",
    "DEGRADED_RATIO",
    "HARD_STOP_RATIO",
    "CostSentinel",
]

#: Tiny tolerance for float comparison so a reservation whose total lands
#: *exactly* on ``hard_budget`` (within rounding noise) is still admitted.
_EPS: float = 1e-9

#: Injectable UTC-aware "now" provider (mirrors the LeaseManager convention).
Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    """Default clock: timezone-aware UTC now (injectable for tests)."""
    return datetime.now(timezone.utc)


def _dt_to_text(dt: datetime) -> str:
    """Serialize a datetime to ISO-8601 text with millisecond precision."""
    return dt.isoformat(timespec="milliseconds")


class BudgetExceededError(RuntimeError):
    """Raised by :meth:`CostSentinel.reserve` when a reservation is refused.

    A reservation is refused when admitting it would make
    ``committed_cost + reserved_cost`` exceed ``hard_budget`` (R27.3), or when
    the cap has already been reached so no new reservation may be created at all
    (R27.4). The corresponding model call MUST NOT be admitted.
    """

    def __init__(
        self,
        *,
        project_id: str,
        committed: float,
        reserved: float,
        requested: float,
        hard_budget: float,
    ) -> None:
        self.project_id = project_id
        self.committed = committed
        self.reserved = reserved
        self.requested = requested
        self.hard_budget = hard_budget
        super().__init__(
            f"budget reservation refused for project {project_id!r}: "
            f"committed={committed} + reserved={reserved} + requested={requested} "
            f"would exceed hard_budget={hard_budget}"
        )


class BudgetHardStopError(BudgetExceededError):
    """Raised by :meth:`CostSentinel.reserve` once a budget hard_stop is in force.

    R17.4 / task 6.3: when cumulative consumption has reached 100% of *any*
    configured budget limit (monthly / project / daily), the platform must
    **not initiate any further billable call**. This couples the threshold
    monitor (:meth:`CostSentinel.check_thresholds`) with the reservation gate
    (R27 / task 6.1): every :meth:`reserve` is refused while a limit is at or
    over 100%, so no model call can be admitted after hard_stop.

    It subclasses :class:`BudgetExceededError` so existing callers that catch
    ``BudgetExceededError`` (e.g. the PermissionGate P2 path) also treat a
    hard_stop as a refusal, while callers that need to distinguish the cause
    can catch this more specific type.
    """

    def __init__(
        self,
        *,
        project_id: str,
        limit_type: "BudgetLimitType",
        consumed: float,
        limit: float,
    ) -> None:
        # Bypass BudgetExceededError.__init__ (different required kwargs) but
        # populate the attributes shared callers rely on.
        RuntimeError.__init__(
            self,
            f"budget hard_stop in force for project {project_id!r}: "
            f"{limit_type.value} consumption {consumed} reached limit {limit}; "
            "no further billable call may be initiated (R17.4)",
        )
        self.project_id = project_id
        self.limit_type = limit_type
        self.consumed = consumed
        self.limit = limit
        # Mirror BudgetExceededError surface for uniform handling.
        self.committed = consumed
        self.reserved = 0.0
        self.requested = 0.0
        self.hard_budget = limit


class ReservationNotFoundError(LookupError):
    """Raised when a settlement targets an unknown ``reservation_id``."""
    def __init__(self, reservation_id: str) -> None:
        self.reservation_id = reservation_id
        super().__init__(f"budget reservation not found: {reservation_id!r}")


class ReservationStateError(RuntimeError):
    """Raised when settling a reservation that is no longer ``reserved``.

    commit / release / mark_failed each terminate an *open* (``reserved``)
    reservation exactly once; attempting to settle one that is already
    ``committed`` / ``released`` / ``failed`` is rejected so a reservation can
    never be double-settled.
    """

    def __init__(self, reservation_id: str, status: str) -> None:
        self.reservation_id = reservation_id
        self.status = status
        super().__init__(
            f"budget reservation {reservation_id!r} is already {status!r}; "
            "only an open 'reserved' reservation can be settled"
        )


@dataclass(frozen=True, slots=True)
class BudgetTotals:
    """A point-in-time view of a project's budget consumption.

    ``committed`` folds in failed reservations (their cost is preserved, never
    dropped, per R27.7); ``reserved`` is the sum of open reservations'
    estimated upper bounds. The core invariant is ``committed + reserved <=
    hard_budget`` (R27.2).
    """

    committed: float
    reserved: float

    @property
    def used(self) -> float:
        """Total budget consumed or earmarked (``committed + reserved``)."""
        return self.committed + self.reserved


# -- Budget threshold monitoring & disposition (task 6.3, R17.1-17.4/17.9) ---

#: Budget_Threshold ratios (Glossary): warning=70%, degraded=90%, hard_stop=100%.
WARNING_RATIO: float = 0.70
DEGRADED_RATIO: float = 0.90
HARD_STOP_RATIO: float = 1.00


class BudgetLimitType(str, Enum):
    """The three budget-limit kinds a User may configure (R17.1).

    Threshold percentages are computed **relative to each limit independently**
    (task 6.3): monthly consumption against ``monthly_limit``, the project's
    all-time consumption against ``project_limit``, the current day's
    consumption against ``daily_limit``.
    """

    MONTHLY = "monthly"
    PROJECT = "project"
    DAILY = "daily"


class BudgetActionLevel(str, Enum):
    """The disposition triggered when a limit's consumption crosses a threshold.

    * ``WARNING`` (>=70%, R17.2) - prompt the User.
    * ``DEGRADED`` (>=90%, R17.3) - move the relevant tasks to DEGRADED_RUNNING.
    * ``HARD_STOP`` (>=100%, R17.4) - hard_stop, pause the Work_Session and
      escalate to Human; no further billable call may be initiated.
    """

    WARNING = "warning"
    DEGRADED = "degraded"
    HARD_STOP = "hard_stop"


# Severity ordering used for edge-triggering (act only on newly reached levels).
_LEVEL_RANK: dict[BudgetActionLevel | None, int] = {
    None: 0,
    BudgetActionLevel.WARNING: 1,
    BudgetActionLevel.DEGRADED: 2,
    BudgetActionLevel.HARD_STOP: 3,
}


@dataclass(frozen=True, slots=True)
class BudgetAction:
    """A single threshold crossing for one budget limit.

    ``ratio = consumed / limit``; ``threshold`` is the crossed Budget_Threshold
    (0.7 / 0.9 / 1.0) and ``level`` the disposition it maps to.
    """

    limit_type: BudgetLimitType
    level: BudgetActionLevel
    limit: float
    consumed: float
    ratio: float
    threshold: float


@runtime_checkable
class BudgetDispositionSink(Protocol):
    """The cross-component disposition boundary the Cost_Sentinel signals through.

    The Cost_Sentinel owns exactly one piece of state - the unified event stream
    (it writes ``BUDGET_THRESHOLD_CROSSED`` events that project into the
    Cost_Ledger). Effects that belong to *other* subsystems are delegated across
    this clean interface, mirroring the ``EscalationHook`` placeholder pattern:

    * :meth:`warn_user` - surface a warning to the User (R17.2).
    * :meth:`degrade_running_tasks` - move the project's relevant tasks to
      DEGRADED_RUNNING and return their ids (R17.3). Task scoping lives in the
      Orchestrator/Runtime_Governor, not here.
    * :meth:`pause_work_session` - pause the active Work_Session (R17.4).
    * :meth:`escalate_to_human` - hand the hard_stop to the Escalation_Gateway
      (spec task 8) and return an opaque reference (R17.4).

    Implementations must be deterministic for testability.
    """

    def warn_user(self, project_id: str, action: BudgetAction) -> None: ...

    def degrade_running_tasks(
        self, project_id: str, action: BudgetAction
    ) -> list[str]: ...

    def pause_work_session(self, project_id: str, action: BudgetAction) -> None: ...

    def escalate_to_human(
        self, project_id: str, action: BudgetAction
    ) -> str | None: ...


@dataclass
class RecordingBudgetDispositionSink:
    """A deterministic no-op :class:`BudgetDispositionSink` that records calls.

    Stands in for the not-yet-wired Orchestrator / session manager /
    Escalation_Gateway (spec task 8). It records every disposition so callers
    and tests can assert the right action fired without those subsystems
    existing yet, and hands back deterministic references.
    """

    warnings: list[BudgetAction] = field(default_factory=list)
    degradations: list[BudgetAction] = field(default_factory=list)
    pauses: list[BudgetAction] = field(default_factory=list)
    escalations: list[BudgetAction] = field(default_factory=list)

    def warn_user(self, project_id: str, action: BudgetAction) -> None:
        self.warnings.append(action)

    def degrade_running_tasks(
        self, project_id: str, action: BudgetAction
    ) -> list[str]:
        self.degradations.append(action)
        return []

    def pause_work_session(self, project_id: str, action: BudgetAction) -> None:
        self.pauses.append(action)

    def escalate_to_human(
        self, project_id: str, action: BudgetAction
    ) -> str | None:
        self.escalations.append(action)
        return f"escalation-{len(self.escalations)}"


# -- Value-aware routing (task 6.5, R17.5-17.9) ------------------------------


class TaskValueClass(str, Enum):
    """The value/risk tier that determines a task's routing target (R17.5-17.8).

    This label is the **deterministic input** to :meth:`CostSentinel.route`. The
    Cost_Sentinel does not itself decide a task's value with an AI - the tier is
    assigned upstream (by the Orchestrator/Supervisor when it builds the task)
    and routing is a pure, table-driven mapping over it, so the same tier always
    routes to the same target (Property 22 determinism).

    * ``LOW_VALUE`` (R17.5) - log organizing / format conversion / table
      generation; routed to a lower-cost model.
    * ``HIGH_VALUE`` (R17.6) - topic selection / claim review / key-experiment
      prioritisation; routed to a stronger model.
    * ``HIGH_RISK_REVIEW`` (R17.7) - independent review of a high-risk
      conclusion; routed to a model heterogeneous with the Executor.
    * ``RULE_AUTOMATABLE`` (R17.8) - a simple tool call a rule system can do;
      handled by the rule system with **no LLM call at all**.
    """

    LOW_VALUE = "low_value"
    HIGH_VALUE = "high_value"
    HIGH_RISK_REVIEW = "high_risk_review"
    RULE_AUTOMATABLE = "rule_automatable"


class RoutingTargetKind(str, Enum):
    """Where a task is routed once its :class:`TaskValueClass` is resolved."""

    LOW_COST_MODEL = "low_cost_model"  # R17.5
    STRONG_MODEL = "strong_model"  # R17.6
    HETEROGENEOUS_VERIFIER_MODEL = "heterogeneous_verifier_model"  # R17.7
    RULE_SYSTEM = "rule_system"  # R17.8 (no LLM)


# Deterministic one-to-one mapping from value tier to routing target kind.
_VALUE_CLASS_TO_KIND: dict[TaskValueClass, RoutingTargetKind] = {
    TaskValueClass.LOW_VALUE: RoutingTargetKind.LOW_COST_MODEL,
    TaskValueClass.HIGH_VALUE: RoutingTargetKind.STRONG_MODEL,
    TaskValueClass.HIGH_RISK_REVIEW: RoutingTargetKind.HETEROGENEOUS_VERIFIER_MODEL,
    TaskValueClass.RULE_AUTOMATABLE: RoutingTargetKind.RULE_SYSTEM,
}


@dataclass(frozen=True, slots=True)
class RoutingPolicy:
    """The deterministic model-selection table backing :meth:`CostSentinel.route`.

    Holds the concrete model picked for each routing kind. ``executor_model`` is
    the model the Executor (Model A) runs on; ``verifier_model`` is the model a
    high-risk independent review is routed to. To honour R17.7 (the reviewer
    must be **heterogeneous** with the Executor) the policy validates at
    construction that the verifier model belongs to a *different* family than the
    Executor model, using :attr:`model_families`. A policy that cannot guarantee
    heterogeneity is rejected up front rather than silently routing a review back
    to the Executor's own family.
    """

    low_cost_model: str
    strong_model: str
    verifier_model: str
    executor_model: str
    model_families: dict[str, str]

    def __post_init__(self) -> None:
        for label, model in (
            ("low_cost_model", self.low_cost_model),
            ("strong_model", self.strong_model),
            ("verifier_model", self.verifier_model),
            ("executor_model", self.executor_model),
        ):
            if not model:
                raise ValueError(f"RoutingPolicy.{label} must be a non-empty model id")
            if model not in self.model_families:
                raise ValueError(
                    f"RoutingPolicy.{label}={model!r} has no entry in model_families"
                )
        # R17.7: the high-risk reviewer must be heterogeneous with the Executor.
        if self.model_families[self.verifier_model] == self.model_families[
            self.executor_model
        ]:
            raise ValueError(
                "RoutingPolicy.verifier_model must belong to a different family "
                "than executor_model (R17.7 heterogeneous review)"
            )

    def family_of(self, model: str) -> str | None:
        """Return the model family of ``model`` (or ``None`` if unknown)."""
        return self.model_families.get(model)


#: A safe default policy: an OpenAI-family Executor reviewed by an
#: Anthropic-family verifier so R17.7 heterogeneity holds out of the box.
DEFAULT_ROUTING_POLICY = RoutingPolicy(
    low_cost_model="gpt-low",
    strong_model="gpt-strong",
    verifier_model="claude-verifier",
    executor_model="gpt-strong",
    model_families={
        "gpt-low": "openai",
        "gpt-strong": "openai",
        "claude-verifier": "anthropic",
    },
)


@dataclass(frozen=True, slots=True)
class RoutingTarget:
    """The deterministic routing decision for one task (task 6.5, R17.5-17.8).

    ``model`` is the concrete model the task is routed to, or ``None`` when the
    task is handled by the rule system. ``uses_llm`` is ``False`` exactly for the
    rule-system route (R17.8: no LLM call is initiated); it is ``True`` for every
    model route. ``executor_model`` records the Executor's model so a
    heterogeneous review can be audited (R17.7).
    """

    value_class: TaskValueClass
    kind: RoutingTargetKind
    model: str | None
    uses_llm: bool
    executor_model: str
    rationale: str


class CostSentinel:
    """Deterministic budget-reservation authority over ``budget_reservations``.

    Parameters
    ----------
    conn:
        The shared :class:`sqlite3.Connection` (schema already applied). The
        caller owns its lifecycle.
    event_store:
        Existing :class:`EventStore` used to append ``MODEL_CALL_RESERVED`` /
        ``MODEL_CALL_SETTLED`` events inside the reservation transaction (the
        only writable state sink, Req 33).
    project_id:
        Project these reservations belong to; the ``hard_budget`` applies to it
        and every total is scoped to it.
    hard_budget:
        The not-AI-modifiable hard cap (Budget.hard_budget). Must be ``>= 0``.
    constitution_version:
        Active constitution version bound to emitted events (R29.2); ``>= 1``.
    clock:
        Injectable UTC-aware "now" provider (defaults to :func:`_utcnow`).
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        event_store: EventStore,
        *,
        project_id: str,
        hard_budget: float,
        budget: Budget | None = None,
        disposition_sink: BudgetDispositionSink | None = None,
        routing_policy: RoutingPolicy | None = None,
        constitution_version: int = 1,
        clock: Clock | None = None,
    ) -> None:
        if hard_budget < 0:
            raise ValueError("hard_budget must be >= 0")
        if constitution_version < 1:
            raise ValueError("constitution_version must be >= 1")
        self._conn = conn
        self._events = event_store
        self._project_id = project_id
        self._hard_budget = float(hard_budget)
        self._budget = budget
        self._sink: BudgetDispositionSink = (
            disposition_sink or RecordingBudgetDispositionSink()
        )
        self._routing_policy: RoutingPolicy = routing_policy or DEFAULT_ROUTING_POLICY
        self._constitution_version = constitution_version
        self._clock: Clock = clock or _utcnow

    @property
    def hard_budget(self) -> float:
        """The project's hard cap (R27.2)."""
        return self._hard_budget

    @property
    def disposition_sink(self) -> BudgetDispositionSink:
        """The disposition boundary threshold actions are signalled through."""
        return self._sink

    @property
    def routing_policy(self) -> RoutingPolicy:
        """The deterministic model-selection table backing :meth:`route`."""
        return self._routing_policy

    # -- reserve (R27.1 / R27.2 / R27.3 / R27.4) -----------------------------
    def reserve(
        self,
        task: Task,
        est_upper_bound: float,
        *,
        provider: str,
        model: str,
        now: datetime | None = None,
    ) -> BudgetReservation:
        """Create a ``reserved`` reservation if it fits under ``hard_budget``.

        Performed in a single ``BEGIN IMMEDIATE`` transaction so the
        read-validate-insert is serialized against concurrent reservers (design:
        事务串行化避免并发超发). If admitting the reservation would push
        ``committed + reserved`` past ``hard_budget`` - which includes the case
        where the cap is already reached - the reservation is **refused**
        (:class:`BudgetExceededError`), nothing is written, and the caller MUST
        NOT admit the model call (R27.3 / R27.4). On success the ``reserved``
        row and its ``MODEL_CALL_RESERVED`` event are committed together (R27.1 /
        R27.8).
        """
        if est_upper_bound < 0:
            raise ValueError("est_upper_bound must be >= 0")
        at = now or self._clock()

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            # R17.4 / task 6.3: once any configured budget limit is at or over
            # 100%, hard_stop is in force and no further billable call may be
            # admitted. Computed from current consumption so the gate holds even
            # across fresh CostSentinel instances (no in-memory flag needed).
            breach = self._hard_stop_breach_in_tx(now=at)
            if breach is not None:
                self._conn.rollback()
                raise BudgetHardStopError(
                    project_id=self._project_id,
                    limit_type=breach.limit_type,
                    consumed=breach.consumed,
                    limit=breach.limit,
                )

            totals = self._totals_in_tx()
            if totals.used + est_upper_bound > self._hard_budget + _EPS:
                # R27.3 / R27.4: refuse; nothing is written, call not admitted.
                self._conn.rollback()
                raise BudgetExceededError(
                    project_id=self._project_id,
                    committed=totals.committed,
                    reserved=totals.reserved,
                    requested=est_upper_bound,
                    hard_budget=self._hard_budget,
                )

            reservation = BudgetReservation(
                reservation_id=uuid.uuid4().hex,
                project_id=self._project_id,
                task_id=task.task_id,
                provider=provider,
                model=model,
                estimated_upper_bound=est_upper_bound,
                actual_cost=None,
                status="reserved",
            )
            self._conn.execute(
                "INSERT INTO budget_reservations ("
                "reservation_id, project_id, task_id, provider, model, "
                "estimated_upper_bound, actual_cost, status, created_at, settled_at"
                ") VALUES (?, ?, ?, ?, ?, ?, NULL, 'reserved', ?, NULL)",
                (
                    reservation.reservation_id,
                    reservation.project_id,
                    reservation.task_id,
                    reservation.provider,
                    reservation.model,
                    reservation.estimated_upper_bound,
                    _dt_to_text(at),
                ),
            )
            self._events.append_in_tx(
                self._make_event(
                    task_id=task.task_id,
                    event_type=EventType.MODEL_CALL_RESERVED,
                    created_at=at,
                    payload={
                        "reservation_id": reservation.reservation_id,
                        "provider": provider,
                        "model": model,
                        "estimated_upper_bound": est_upper_bound,
                        "committed_before": totals.committed,
                        "reserved_before": totals.reserved,
                        "hard_budget": self._hard_budget,
                    },
                )
            )
            self._conn.commit()
        except BudgetExceededError:
            raise
        except Exception:
            self._conn.rollback()
            raise
        return reservation

    # -- commit (R27.5) ------------------------------------------------------
    def commit(
        self,
        reservation_id: str,
        actual_cost: float,
        *,
        now: datetime | None = None,
    ) -> BudgetReservation:
        """Settle a completed call at ``actual_cost`` (R27.5).

        Moves the cost into ``committed`` and releases the reservation's excess
        (``estimated_upper_bound - actual_cost``) back to the budget by recording
        ``actual_cost`` rather than the estimate. Emits ``MODEL_CALL_SETTLED``
        with ``settlement = committed``.
        """
        if actual_cost < 0:
            raise ValueError("actual_cost must be >= 0")
        at = now or self._clock()

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._load_open_reservation_in_tx(reservation_id)
            released_excess = max(0.0, float(row["estimated_upper_bound"]) - actual_cost)
            self._conn.execute(
                "UPDATE budget_reservations "
                "SET status = 'committed', actual_cost = ?, settled_at = ? "
                "WHERE reservation_id = ?",
                (actual_cost, _dt_to_text(at), reservation_id),
            )
            self._events.append_in_tx(
                self._make_event(
                    task_id=row["task_id"],
                    event_type=EventType.MODEL_CALL_SETTLED,
                    created_at=at,
                    payload={
                        "settlement": "committed",
                        "reservation_id": reservation_id,
                        "estimated_upper_bound": float(row["estimated_upper_bound"]),
                        "actual_cost": actual_cost,
                        "released_excess": released_excess,
                    },
                )
            )
            self._conn.commit()
            return self._fetch_reservation(reservation_id)
        except Exception:
            self._conn.rollback()
            raise

    # -- release (R27.6) -----------------------------------------------------
    def release(
        self, reservation_id: str, *, now: datetime | None = None
    ) -> BudgetReservation:
        """Release a never-happened / aborted call's whole reservation (R27.6).

        Sets ``status = released`` and frees the full reserved amount. Emits
        ``MODEL_CALL_SETTLED`` with ``settlement = released``.
        """
        at = now or self._clock()

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._load_open_reservation_in_tx(reservation_id)
            self._conn.execute(
                "UPDATE budget_reservations "
                "SET status = 'released', settled_at = ? WHERE reservation_id = ?",
                (_dt_to_text(at), reservation_id),
            )
            self._events.append_in_tx(
                self._make_event(
                    task_id=row["task_id"],
                    event_type=EventType.MODEL_CALL_SETTLED,
                    created_at=at,
                    payload={
                        "settlement": "released",
                        "reservation_id": reservation_id,
                        "estimated_upper_bound": float(row["estimated_upper_bound"]),
                        "released_amount": float(row["estimated_upper_bound"]),
                    },
                )
            )
            self._conn.commit()
            return self._fetch_reservation(reservation_id)
        except Exception:
            self._conn.rollback()
            raise

    # -- mark_failed (R27.7) -------------------------------------------------
    def mark_failed(
        self,
        reservation_id: str,
        *,
        error: str = "settlement_failed",
        actual_cost: float | None = None,
        now: datetime | None = None,
    ) -> BudgetReservation:
        """Record a settlement exception without dropping the cost (R27.7).

        Sets ``status = failed`` and appends an exception record. The cost is
        **never silently dropped**: a failed reservation keeps consuming budget
        at ``actual_cost`` when known, otherwise at its
        ``estimated_upper_bound`` (see :meth:`_totals_in_tx`). Emits
        ``MODEL_CALL_SETTLED`` with ``settlement = failed``.
        """
        if actual_cost is not None and actual_cost < 0:
            raise ValueError("actual_cost must be >= 0")
        at = now or self._clock()

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._load_open_reservation_in_tx(reservation_id)
            est = float(row["estimated_upper_bound"])
            charged = est if actual_cost is None else actual_cost
            self._conn.execute(
                "UPDATE budget_reservations "
                "SET status = 'failed', actual_cost = ?, settled_at = ? "
                "WHERE reservation_id = ?",
                (actual_cost, _dt_to_text(at), reservation_id),
            )
            self._events.append_in_tx(
                self._make_event(
                    task_id=row["task_id"],
                    event_type=EventType.MODEL_CALL_SETTLED,
                    created_at=at,
                    payload={
                        "settlement": "failed",
                        "reservation_id": reservation_id,
                        "estimated_upper_bound": est,
                        "actual_cost": actual_cost,
                        "charged_to_budget": charged,
                        "error": error,
                    },
                )
            )
            self._conn.commit()
            return self._fetch_reservation(reservation_id)
        except Exception:
            self._conn.rollback()
            raise

    # -- reads ----------------------------------------------------------------
    def totals(self) -> BudgetTotals:
        """Current ``committed`` / ``reserved`` totals for the project (R27.2)."""
        return self._totals_in_tx()

    def get(self, reservation_id: str) -> BudgetReservation | None:
        """Fetch a single reservation by id, or ``None`` if absent."""
        row = self._conn.execute(
            "SELECT * FROM budget_reservations WHERE reservation_id = ?",
            (reservation_id,),
        ).fetchone()
        return self._row_to_reservation(row) if row is not None else None

    # -- threshold monitoring & disposition (task 6.3, R17.1-17.4/17.9) ------
    def check_thresholds(
        self, project_id: str | None = None, *, now: datetime | None = None
    ) -> list[BudgetAction]:
        """Evaluate the three budget limits and dispatch threshold dispositions.

        For each configured limit (monthly / project / daily) the cumulative
        consumption is compared against that limit independently (task 6.3):

        * >=70% (R17.2) -> ``WARNING``: prompt the User.
        * >=90% (R17.3) -> ``DEGRADED``: move relevant tasks to DEGRADED_RUNNING.
        * >=100% (R17.4) -> ``HARD_STOP``: hard_stop, pause the Work_Session and
          escalate to Human; thereafter :meth:`reserve` refuses every call
          (:class:`BudgetHardStopError`), so no further billable call is made.

        The returned list is a **snapshot** of every limit currently at or above
        the warning threshold. Side effects are **edge-triggered**: a
        ``BUDGET_THRESHOLD_CROSSED`` event is appended (projecting into the
        Cost_Ledger, R17.9) and the disposition sink invoked only when a limit
        reaches a *newly higher* level than already recorded in the event
        stream, so repeated calls do not re-fire warnings/pauses/escalations.

        ``project_id`` is accepted for interface parity with the design sketch;
        a :class:`CostSentinel` is already project-scoped, so a mismatching id
        raises :class:`ValueError`. With no :class:`Budget` configured the
        monitor is inert and returns an empty list.
        """
        if project_id is not None and project_id != self._project_id:
            raise ValueError(
                f"CostSentinel is scoped to project {self._project_id!r}, "
                f"not {project_id!r}"
            )
        if self._budget is None:
            return []
        at = now or self._clock()

        actions: list[BudgetAction] = []
        for limit_type, consumed, limit in self._consumption_by_limit(at):
            classified = self._classify(limit_type, consumed, limit)
            if classified is None:
                continue
            actions.append(classified)
            recorded = self._recorded_level_in_stream(limit_type)
            if _LEVEL_RANK[classified.level] <= _LEVEL_RANK[recorded]:
                continue  # already actioned at this or a higher level
            self._emit_threshold_event(classified, at)
            self._dispatch_disposition(classified)
        return actions

    # -- value-aware routing (task 6.5, R17.5-17.9) --------------------------
    def route(
        self,
        task: Task,
        value_class: TaskValueClass,
        *,
        now: datetime | None = None,
    ) -> RoutingTarget:
        """Deterministically route ``task`` by its value/risk tier (R17.5-17.8).

        The routing is a pure, table-driven mapping over ``value_class`` (the
        Cost_Sentinel never asks an AI to decide a task's value):

        * ``LOW_VALUE`` -> lower-cost model (R17.5).
        * ``HIGH_VALUE`` -> stronger model (R17.6).
        * ``HIGH_RISK_REVIEW`` -> a model **heterogeneous** with the Executor,
          guaranteed by :class:`RoutingPolicy` construction-time validation
          (R17.7).
        * ``RULE_AUTOMATABLE`` -> the rule system, with ``uses_llm = False`` so
          **no LLM call is initiated at all** (R17.8).

        Every routing disposition is recorded to the unified event stream as a
        ``MODEL_ROUTED`` event, which projects into the Cost_Ledger carrying the
        task, chosen model and decision value (R17.9). The same ``value_class``
        always yields the same :class:`RoutingTarget` (Property 22 determinism).
        """
        at = now or self._clock()
        kind = _VALUE_CLASS_TO_KIND[value_class]
        policy = self._routing_policy

        if kind is RoutingTargetKind.LOW_COST_MODEL:
            model: str | None = policy.low_cost_model
            uses_llm = True
            rationale = "low-value task routed to a lower-cost model (R17.5)"
        elif kind is RoutingTargetKind.STRONG_MODEL:
            model = policy.strong_model
            uses_llm = True
            rationale = "high-value task routed to a stronger model (R17.6)"
        elif kind is RoutingTargetKind.HETEROGENEOUS_VERIFIER_MODEL:
            model = policy.verifier_model
            uses_llm = True
            rationale = (
                "high-risk review routed to a model heterogeneous with the "
                "Executor (R17.7)"
            )
        else:  # RoutingTargetKind.RULE_SYSTEM
            model = None
            uses_llm = False
            rationale = "rule-automatable task handled by rule system, no LLM (R17.8)"

        target = RoutingTarget(
            value_class=value_class,
            kind=kind,
            model=model,
            uses_llm=uses_llm,
            executor_model=policy.executor_model,
            rationale=rationale,
        )
        self._emit_routing_event(task, target, at)
        return target

    # -- internals -----------------------------------------------------------
    def _totals_in_tx(self) -> BudgetTotals:
        """Compute committed/reserved totals scoped to the project.

        ``committed`` = settled committed costs + failed reservations' charged
        amount (``actual_cost`` if known else ``estimated_upper_bound``), so a
        failed settlement's cost is preserved and keeps reducing available
        budget (R27.7). ``reserved`` = open reservations' estimated upper bounds.
        ``released`` reservations contribute nothing.
        """
        committed = 0.0
        reserved = 0.0
        rows = self._conn.execute(
            "SELECT status, estimated_upper_bound, actual_cost "
            "FROM budget_reservations WHERE project_id = ?",
            (self._project_id,),
        ).fetchall()
        for row in rows:
            status = row["status"]
            est = float(row["estimated_upper_bound"])
            actual = row["actual_cost"]
            if status == "reserved":
                reserved += est
            elif status == "committed":
                committed += float(actual) if actual is not None else est
            elif status == "failed":
                # Cost is never silently dropped (R27.7).
                committed += float(actual) if actual is not None else est
            # "released" contributes nothing.
        return BudgetTotals(committed=committed, reserved=reserved)

    # -- threshold internals (task 6.3) --------------------------------------
    @staticmethod
    def _charged(status: str, est: float, actual: float | None) -> float:
        """Budget a reservation consumes for threshold/total accounting.

        Mirrors :meth:`_totals_in_tx`: an open ``reserved`` row is charged at its
        estimate; ``committed`` / ``failed`` at ``actual_cost`` when known else
        the estimate (cost is never silently dropped, R27.7); ``released`` rows
        consume nothing.
        """
        if status == "reserved":
            return est
        if status in ("committed", "failed"):
            return float(actual) if actual is not None else est
        return 0.0  # released

    def _consumption_by_limit(
        self, now: datetime
    ) -> list[tuple[BudgetLimitType, float, float]]:
        """Cumulative consumption vs. each configured limit (task 6.3, R17.1).

        Thresholds are relative to each limit independently: ``project`` against
        the project's all-time consumption, ``monthly`` against the current
        calendar month's, ``daily`` against the current calendar day's. Only
        limits configured ``> 0`` are returned (a ``0`` limit is treated as
        unset to avoid division by zero).
        """
        assert self._budget is not None
        month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

        project_used = 0.0
        monthly_used = 0.0
        daily_used = 0.0
        rows = self._conn.execute(
            "SELECT status, estimated_upper_bound, actual_cost, created_at "
            "FROM budget_reservations WHERE project_id = ?",
            (self._project_id,),
        ).fetchall()
        for row in rows:
            charged = self._charged(
                row["status"], float(row["estimated_upper_bound"]), row["actual_cost"]
            )
            if charged == 0.0:
                continue
            project_used += charged
            created = _text_to_dt(row["created_at"])
            if created >= month_start:
                monthly_used += charged
            if created >= day_start:
                daily_used += charged

        out: list[tuple[BudgetLimitType, float, float]] = []
        for limit_type, used, limit in (
            (BudgetLimitType.MONTHLY, monthly_used, self._budget.monthly_limit),
            (BudgetLimitType.PROJECT, project_used, self._budget.project_limit),
            (BudgetLimitType.DAILY, daily_used, self._budget.daily_limit),
        ):
            if limit > 0.0:
                out.append((limit_type, used, float(limit)))
        return out

    @staticmethod
    def _classify(
        limit_type: BudgetLimitType, consumed: float, limit: float
    ) -> BudgetAction | None:
        """Map a limit's consumption ratio onto its Budget_Threshold disposition."""
        ratio = consumed / limit
        if ratio >= HARD_STOP_RATIO - _EPS:
            level, threshold = BudgetActionLevel.HARD_STOP, HARD_STOP_RATIO
        elif ratio >= DEGRADED_RATIO - _EPS:
            level, threshold = BudgetActionLevel.DEGRADED, DEGRADED_RATIO
        elif ratio >= WARNING_RATIO - _EPS:
            level, threshold = BudgetActionLevel.WARNING, WARNING_RATIO
        else:
            return None
        return BudgetAction(
            limit_type=limit_type,
            level=level,
            limit=limit,
            consumed=consumed,
            ratio=ratio,
            threshold=threshold,
        )

    def _hard_stop_breach_in_tx(self, *, now: datetime) -> BudgetAction | None:
        """Return a hard_stop crossing if any configured limit is at/over 100%.

        Used by :meth:`reserve` to refuse every call once hard_stop is in force
        (R17.4). Returns ``None`` when no budget is configured or no limit has
        reached 100%.
        """
        if self._budget is None:
            return None
        for limit_type, consumed, limit in self._consumption_by_limit(now):
            if consumed / limit >= HARD_STOP_RATIO - _EPS:
                return BudgetAction(
                    limit_type=limit_type,
                    level=BudgetActionLevel.HARD_STOP,
                    limit=limit,
                    consumed=consumed,
                    ratio=consumed / limit,
                    threshold=HARD_STOP_RATIO,
                )
        return None

    def _recorded_level_in_stream(
        self, limit_type: BudgetLimitType
    ) -> BudgetActionLevel | None:
        """Highest disposition level already recorded for ``limit_type``.

        Reads prior ``BUDGET_THRESHOLD_CROSSED`` events for this project/limit so
        dispositions are edge-triggered (fired once per newly reached level).
        """
        rows = self._conn.execute(
            "SELECT payload_json FROM events "
            "WHERE event_type = ? AND project_id = ?",
            (EventType.BUDGET_THRESHOLD_CROSSED.value, self._project_id),
        ).fetchall()
        best: BudgetActionLevel | None = None
        for row in rows:
            payload = json.loads(row["payload_json"])
            if payload.get("limit_type") != limit_type.value:
                continue
            try:
                level = BudgetActionLevel(payload.get("level"))
            except ValueError:
                continue
            if _LEVEL_RANK[level] > _LEVEL_RANK[best]:
                best = level
        return best

    def _emit_threshold_event(self, action: BudgetAction, at: datetime) -> None:
        """Append a ``BUDGET_THRESHOLD_CROSSED`` event (R17.9 -> Cost_Ledger)."""
        self._events.append(
            self._make_event(
                task_id=None,
                event_type=EventType.BUDGET_THRESHOLD_CROSSED,
                created_at=at,
                payload={
                    "limit_type": action.limit_type.value,
                    "level": action.level.value,
                    "threshold": action.threshold,
                    "limit": action.limit,
                    "consumed": action.consumed,
                    "ratio": action.ratio,
                },
            )
        )

    def _emit_routing_event(
        self, task: Task, target: RoutingTarget, at: datetime
    ) -> None:
        """Append a ``MODEL_ROUTED`` event (R17.9 -> Cost_Ledger).

        Records the task, chosen model and decision value (``value_class``) for
        every routing disposition, so each route is auditable in the Cost_Ledger.
        For the rule-system route ``model`` is ``null`` and ``uses_llm`` is
        ``false``, evidencing that no billable LLM call was initiated (R17.8).
        """
        self._events.append(
            self._make_event(
                task_id=task.task_id,
                event_type=EventType.MODEL_ROUTED,
                created_at=at,
                payload={
                    "value_class": target.value_class.value,
                    "kind": target.kind.value,
                    "model": target.model,
                    "uses_llm": target.uses_llm,
                    "executor_model": target.executor_model,
                    "rationale": target.rationale,
                },
            )
        )

    def _dispatch_disposition(self, action: BudgetAction) -> None:
        """Signal the disposition for ``action`` across the clean sink boundary.

        WARNING -> warn the User (R17.2); DEGRADED -> move relevant tasks to
        DEGRADED_RUNNING (R17.3); HARD_STOP -> pause the Work_Session and
        escalate to Human (R17.4). Cross-subsystem effects are delegated; the
        Cost_Sentinel itself only owns the event-stream record above.
        """
        if action.level is BudgetActionLevel.WARNING:
            self._sink.warn_user(self._project_id, action)
        elif action.level is BudgetActionLevel.DEGRADED:
            self._sink.degrade_running_tasks(self._project_id, action)
        elif action.level is BudgetActionLevel.HARD_STOP:
            self._sink.pause_work_session(self._project_id, action)
            self._sink.escalate_to_human(self._project_id, action)

    def _load_open_reservation_in_tx(self, reservation_id: str) -> sqlite3.Row:
        """Load a reservation that must be open (``reserved``) for settlement.

        Raises :class:`ReservationNotFoundError` if absent or
        :class:`ReservationStateError` if already settled, rolling back the
        in-progress transaction first so the connection is left clean.
        """
        row = self._conn.execute(
            "SELECT * FROM budget_reservations WHERE reservation_id = ?",
            (reservation_id,),
        ).fetchone()
        if row is None:
            self._conn.rollback()
            raise ReservationNotFoundError(reservation_id)
        if row["status"] != "reserved":
            self._conn.rollback()
            raise ReservationStateError(reservation_id, row["status"])
        return row

    def _fetch_reservation(self, reservation_id: str) -> BudgetReservation:
        row = self._conn.execute(
            "SELECT * FROM budget_reservations WHERE reservation_id = ?",
            (reservation_id,),
        ).fetchone()
        assert row is not None  # just-written row always exists
        return self._row_to_reservation(row)

    @staticmethod
    def _row_to_reservation(row: sqlite3.Row) -> BudgetReservation:
        return BudgetReservation(
            reservation_id=row["reservation_id"],
            project_id=row["project_id"],
            task_id=row["task_id"],
            provider=row["provider"],
            model=row["model"],
            estimated_upper_bound=float(row["estimated_upper_bound"]),
            actual_cost=(
                None if row["actual_cost"] is None else float(row["actual_cost"])
            ),
            status=row["status"],
        )

    def _make_event(
        self,
        *,
        task_id: str | None,
        event_type: EventType,
        created_at: datetime,
        payload: dict,
    ) -> Event:
        # Budget-threshold events are project-scoped (no task); fall back to a
        # stable project correlation id so the immutable Event stays valid.
        correlation_id = task_id if task_id is not None else f"budget:{self._project_id}"
        return Event(
            event_id=uuid.uuid4().hex,
            project_id=self._project_id,
            task_id=task_id,
            event_type=event_type,
            payload_json=payload,
            created_at=created_at,
            actor_type="control_plane",
            actor_id="cost_sentinel",
            constitution_version=self._constitution_version,
            correlation_id=correlation_id,
            causation_id=None,
        )
