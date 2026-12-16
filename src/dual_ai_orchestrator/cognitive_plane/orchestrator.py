"""Orchestrator: Work_Session loop orchestration + structured-request validation.

Spec tasks 14.1 / 14.3 / 14.5 / 14.7 (Requirements 5, 6, 7). This is the
cognitive-plane scheduler that drives the *work -> supervise -> verify* loop, but
it is itself **pure deterministic control flow**: it makes no AI semantic
judgement and imports no Provider SDK. The three AI roles are reached only
through their wrappers (:class:`ExecutorRole` / :class:`SupervisorRole`), which
in turn call models through the :class:`ProviderAdapter` abstraction; the
Orchestrator only sequences them, validates the *structure* of their outputs and
records the loop's bookkeeping. In tests the roles are backed by a fake adapter
feeding scripted completions, so the whole loop is deterministic.

It realises the design's ``Orchestrator`` interface for these four concerns and
reuses (never re-implements) the surrounding load-bearing components:

* **14.1 - Work_Session start + Cycle loop (R5.1 / R5.4 / R5.6 / R5.7 / R5.8 /
  R5.10).** :meth:`start_work_session` creates a session with the Executor as
  the active role (R5.1) and rejects a second start while the same Project
  already has a running Work_Session (R5.8). :meth:`run_cycles` keeps executing
  subsequent Cycles **while** the session is running, the completed-Cycle count
  is below the Iteration_Limit and no stop has been requested (R5.6); when the
  Iteration_Limit is reached it pauses the session and sets it to the
  awaiting-human state (R5.7). :meth:`complete_cycle` records each completed
  Cycle to the Run_Log (R5.4) and writes an atomic checkpoint (R24.1); a Run_Log
  write failure pauses the session and surfaces the error (R5.10 / R22.6).

* **14.3 - Decision_Request validation + ledger handoff (R6.1 / R6.2 / R6.3 /
  R6.4).** :meth:`submit_decision_request` validates that every R6.1 field is
  present; an incomplete request is rejected, **not** forwarded to the
  Supervisor and **not** recorded as a formal Decision_Ledger entry (R6.3); a
  complete request is recorded to the Decision_Ledger (a ``DECISION_REQUESTED``
  event) and handed off to the Supervisor (R6.4).

* **14.5 - Executor->User query interception (R6.5 / R25.1).**
  :meth:`intercept_user_query` intercepts any Executor query aimed at the User
  that was not submitted as a Decision_Request, blocks it from reaching the User
  and demands it be re-submitted in Decision_Request form.

* **14.7 - Supervisor_Decision validation + application (R7.6 / R5.3 / R7.7 /
  R5.4).** :meth:`apply_supervisor_decision` validates every R7.1 field; an
  incomplete decision is rejected and the Executor is **not** resumed on it
  (R7.6). A complete ``AUTO_DECIDE`` decision is turned into a Directive and the
  Executor is resumed (R5.3). Every applied decision is recorded to the
  Decision_Ledger together with its Triage, confidence and rationale (R7.7).

The Orchestrator never mutates the append-only event stream out of band: all
durable records go through the canonical :class:`EventStore` / :class:`RunLog` /
:class:`CheckpointStore`, and the four Ledger views are read-only projections of
those events (Req 33).
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from dual_ai_orchestrator.common.models import (
    DecisionRequest,
    Event,
    EventType,
    SupervisorDecision,
    Triage,
    WorkSession,
)
from dual_ai_orchestrator.persistence.checkpoint_store import (
    CheckpointStore,
    CheckpointWriteError,
)
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.persistence.run_log import RunLog, RunLogWriteError

__all__ = [
    "DECISION_REQUEST_REQUIRED_FIELDS",
    "SUPERVISOR_DECISION_REQUIRED_FIELDS",
    "ACTIVE_ROLE_EXECUTOR",
    "OrchestratorError",
    "ActiveSessionExistsError",
    "SessionNotFoundError",
    "StartResult",
    "SubmitResult",
    "InterceptResult",
    "ApplyResult",
    "CycleStep",
    "CycleOutcome",
    "Orchestrator",
]

# R6.1: the fixed fields every Decision_Request must carry (Property 4).
DECISION_REQUEST_REQUIRED_FIELDS: tuple[str, ...] = (
    "current_objective",
    "completed",
    "decision_to_make",
    "options",
    "evidence_per_option",
    "cost_and_duration",
    "reversibility",
    "main_uncertainty",
    "recommended_choice",
    "if_postponed",
)

# R7.1: the fixed fields every Supervisor_Decision must carry (Property 5).
SUPERVISOR_DECISION_REQUIRED_FIELDS: tuple[str, ...] = (
    "decision",
    "why",
    "missing_evidence",
    "required_validation",
    "allowed_actions",
    "forbidden_shortcuts",
    "confidence",
    "escalate_to_human",
    "triage",
)

#: R5.1: the active role set when a Work_Session starts.
ACTIVE_ROLE_EXECUTOR = "executor"

# WorkSession.status literals (mirror common.models.WorkSession).
_RUNNING = "RUNNING"
_PAUSED = "PAUSED"
_NEEDS_HUMAN = "NEEDS_HUMAN"
_COMPLETED = "COMPLETED"

# Triage -> the Decision_Ledger event_type recorded when the decision is applied
# (R7.7). All three belong to the Decision_Ledger projection (see
# ``ledger_projection.LEDGER_EVENT_TYPES``).
_TRIAGE_EVENT_TYPE: dict[Triage, EventType] = {
    Triage.AUTO_DECIDE: EventType.DECISION_APPROVED,
    Triage.REQUEST_EVIDENCE: EventType.EVIDENCE_REQUIRED,
    Triage.ESCALATE_HUMAN: EventType.HUMAN_ESCALATED,
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class OrchestratorError(RuntimeError):
    """Base error for the Orchestrator surface."""


class ActiveSessionExistsError(OrchestratorError):
    """Raised when starting a Work_Session for a Project that already has one running (R5.8)."""


class SessionNotFoundError(OrchestratorError):
    """Raised when a loop/Cycle operation targets an unknown Work_Session."""


# ---------------------------------------------------------------------------
# Result value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StartResult:
    """Outcome of :meth:`Orchestrator.start_work_session` (R5.1 / R5.8).

    On success ``ok`` is ``True``, ``session`` is the created (RUNNING)
    Work_Session and ``active_role`` is the Executor (R5.1). On rejection ``ok``
    is ``False``, ``session`` is the already-running session and ``message``
    names the conflict (R5.8).
    """

    ok: bool
    session: WorkSession | None
    active_role: str | None
    message: str


@dataclass(frozen=True, slots=True)
class SubmitResult:
    """Outcome of :meth:`Orchestrator.submit_decision_request` (R6.2-R6.4).

    On a complete request ``accepted`` is ``True``, ``decision_request`` is the
    validated model, ``ledger_event`` is the recorded ``DECISION_REQUESTED``
    event and ``forwarded_to_supervisor`` is ``True`` (R6.4). On an incomplete
    request ``accepted`` is ``False``, ``missing_fields`` lists the absent R6.1
    fields, nothing is forwarded and no ledger entry is written (R6.3).
    """

    accepted: bool
    message: str
    decision_request: DecisionRequest | None = None
    missing_fields: tuple[str, ...] = ()
    forwarded_to_supervisor: bool = False
    ledger_event: Event | None = None


@dataclass(frozen=True, slots=True)
class InterceptResult:
    """Outcome of :meth:`Orchestrator.intercept_user_query` (R6.5 / R25.1).

    A non-structured Executor query aimed at the User is always intercepted:
    ``intercepted`` is ``True``, ``delivered_to_user`` is ``False`` and
    ``message`` instructs the Executor to re-submit as a Decision_Request.
    """

    intercepted: bool
    delivered_to_user: bool
    message: str
    raw_query: str


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """Outcome of :meth:`Orchestrator.apply_supervisor_decision` (R7.6/R5.3/R7.7).

    On a complete decision ``accepted`` is ``True`` and the decision is recorded
    to the Decision_Ledger (``ledger_event``) with its Triage / confidence /
    rationale (R7.7); for ``AUTO_DECIDE`` a Directive is produced and the
    Executor is resumed (``resumed_executor`` is ``True``, R5.3); for
    ``ESCALATE_HUMAN`` ``escalated`` is ``True``. On an incomplete decision
    ``accepted`` is ``False``, ``missing_fields`` lists the absent R7.1 fields
    and the Executor is **not** resumed (R7.6).
    """

    accepted: bool
    message: str
    triage: Triage | None = None
    missing_fields: tuple[str, ...] = ()
    resumed_executor: bool = False
    escalated: bool = False
    directive: str | None = None
    ledger_event: Event | None = None


@dataclass(frozen=True, slots=True)
class CycleStep:
    """The content a single Cycle produced, to be persisted by :meth:`complete_cycle`.

    The Orchestrator loop obtains one of these per Cycle from a deterministic
    ``cycle_step`` callable (which, in production, drives the Executor /
    Supervisor / Verifier through their wrappers). The Orchestrator itself stays
    AI-free: it only records what the step produced.

    Attributes
    ----------
    decision_request / supervisor_decision:
        The Cycle's structured request / decision, recorded to the Run_Log
        (R5.4). Either may be ``None`` for a Cycle that did not reach a fork.
    events:
        Domain events produced during the Cycle, persisted atomically inside the
        checkpoint (so the Ledger projections stay consistent; R24.1).
    artifact:
        The current Artifact at the end of the Cycle, if any (persisted in the
        checkpoint).
    run_log_note:
        Optional free-text note recorded with the Cycle marker in the Run_Log.
    """

    decision_request: Any = None
    supervisor_decision: Any = None
    events: tuple[Event, ...] = ()
    artifact: Any = None
    run_log_note: str | None = None


@dataclass(frozen=True, slots=True)
class CycleOutcome:
    """Outcome of completing one Cycle (R5.4 / R5.6 / R5.7 / R24.1 / R5.10).

    Attributes
    ----------
    ok:
        ``True`` when the Cycle was recorded and checkpointed successfully.
    session:
        The Work_Session after the Cycle (its ``completed_cycles`` incremented
        and its ``status`` possibly changed to the awaiting-human state).
    should_continue:
        ``True`` when the loop should run a further Cycle (still RUNNING and the
        Iteration_Limit not yet reached; R5.6).
    paused:
        ``True`` when the session was paused this Cycle (limit reached -> R5.7,
        or a write failure -> R5.10).
    reason:
        Machine-readable reason for a pause / stop, or ``None``.
    checkpoint_id:
        The atomic checkpoint written for the Cycle (R24.1), or ``None`` on
        failure.
    error:
        A human-readable error when ``ok`` is ``False`` (R5.10).
    """

    ok: bool
    session: WorkSession
    should_continue: bool
    paused: bool = False
    reason: str | None = None
    checkpoint_id: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    """Deterministic Work_Session loop orchestration + field validation (Req 5/6/7).

    The caller owns the :class:`sqlite3.Connection` lifecycle; this class issues
    no DDL and reuses the canonical persistence components.

    Parameters
    ----------
    conn:
        Open connection with the schema applied.
    project_id:
        The Project this Orchestrator drives. Decision-ledger events and session
        rows are bound to it.
    constitution_version:
        The active constitution version bound onto every appended event (R29.2).
    human_control:
        Optional human-in-the-loop control surface (spec task 22.1). When
        supplied, the loop reuses its cooperative-stop marker
        (:meth:`HumanControl.is_stop_requested`) and pause transition rather than
        re-implementing stop/resume (R21.1).
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        project_id: str,
        constitution_version: int = 1,
        human_control: Any = None,
    ) -> None:
        self._conn = conn
        self._project_id = project_id
        self._constitution_version = constitution_version
        self._human_control = human_control
        self._events = EventStore(conn)
        self._run_log = RunLog(conn)
        self._checkpoints = CheckpointStore(conn)

    # ------------------------------------------------------------------
    # 14.1 - Work_Session start (R5.1 / R5.8)
    # ------------------------------------------------------------------
    def start_work_session(
        self,
        project_id: str | None = None,
        *,
        iteration_limit: int | None = None,
        session_id: str | None = None,
    ) -> StartResult:
        """Create a Work_Session with the Executor active, or reject (R5.1/R5.8).

        Per R5.1, when the Project has no running Work_Session a new session is
        created in the ``RUNNING`` state with the Executor as the active role.
        Per R5.8, if the Project already has a running Work_Session the request
        is rejected with an error naming the existing session and no new session
        is created.

        ``iteration_limit`` defaults to the Project's configured limit (read from
        the ``projects`` table); supply it explicitly when no Project row exists.
        """
        pid = project_id or self._project_id

        existing = self._find_running_session(pid)
        if existing is not None:
            return StartResult(
                ok=False,
                session=existing,
                active_role=None,
                message=(
                    f"cannot start a Work_Session: Project {pid!r} already has a "
                    f"running Work_Session {existing.session_id!r} (R5.8)"
                ),
            )

        limit = iteration_limit if iteration_limit is not None else self._project_iteration_limit(pid)
        if limit is None:
            raise OrchestratorError(
                f"no iteration_limit supplied and Project {pid!r} has no projects row"
            )

        sid = session_id or f"sess-{uuid.uuid4().hex[:12]}"
        session = WorkSession(
            session_id=sid,
            project_id=pid,
            status=_RUNNING,
            completed_cycles=0,
            iteration_limit=limit,
        )
        self._insert_session(session)
        # R5.1: Executor is the active role from the start; surface it in the
        # live progress snapshot (R22.3).
        self._run_log.update_progress(
            sid, cycle_seq=0, active_role=ACTIVE_ROLE_EXECUTOR, task_state=_RUNNING
        )
        self._run_log.record_state_change(
            sid, prev_state=None, new_state=_RUNNING, role_source="control_plane"
        )
        return StartResult(
            ok=True,
            session=session,
            active_role=ACTIVE_ROLE_EXECUTOR,
            message=(
                f"Work_Session {sid!r} started for Project {pid!r}; Executor is the "
                "active role (R5.1)"
            ),
        )

    # ------------------------------------------------------------------
    # 14.3 - Decision_Request validation + ledger handoff (R6.1-R6.4)
    # ------------------------------------------------------------------
    def submit_decision_request(
        self,
        decision_request: DecisionRequest | Mapping[str, Any],
        *,
        task_id: str | None = None,
        correlation_id: str | None = None,
        causation_id: str | None = None,
        session_id: str | None = None,
    ) -> SubmitResult:
        """Validate a Decision_Request, then record + hand off, or reject (R6.2-R6.4).

        R6.2 checks every R6.1 field is present and well-formed. If any field is
        missing (or the request is otherwise malformed), the request is rejected,
        is **not** forwarded to the Supervisor and **no** formal Decision_Ledger
        entry is written (R6.3, Property 4). If the request is complete it is
        recorded to the Decision_Ledger as a ``DECISION_REQUESTED`` event and
        handed off to the Supervisor (R6.4).
        """
        validated, missing, error = self._validate_decision_request(decision_request)
        if validated is None:
            detail = (
                f"missing required field(s): {', '.join(missing)}"
                if missing
                else f"malformed Decision_Request: {error}"
            )
            return SubmitResult(
                accepted=False,
                message=(
                    f"Decision_Request rejected and not forwarded to the Supervisor; "
                    f"{detail}. Executor must complete the fields and re-submit (R6.3)"
                ),
                missing_fields=tuple(missing),
            )

        # R6.4: a complete request is recorded to the Decision_Ledger and handed
        # off to the Supervisor.
        corr = correlation_id or (f"dr:{task_id}" if task_id else f"dr:{uuid.uuid4().hex[:8]}")
        event = self._append_event(
            EventType.DECISION_REQUESTED,
            actor_type="executor",
            actor_id="executor",
            payload={"decision_request": validated.model_dump()},
            task_id=task_id,
            correlation_id=corr,
            causation_id=causation_id,
        )
        if session_id is not None:
            # R5.4 visibility: also reflect the request in the Run_Log time-series.
            self._run_log.record_decision_request(session_id, validated)
        return SubmitResult(
            accepted=True,
            message="Decision_Request complete; recorded to Decision_Ledger and "
            "forwarded to the Supervisor (R6.4)",
            decision_request=validated,
            forwarded_to_supervisor=True,
            ledger_event=event,
        )

    # ------------------------------------------------------------------
    # 14.5 - Executor->User query interception (R6.5 / R25.1)
    # ------------------------------------------------------------------
    def intercept_user_query(self, raw_query: str) -> InterceptResult:
        """Intercept a non-structured Executor query aimed at the User (R6.5/R25.1).

        Any Executor message intended for the User that is not a structured
        Decision_Request is intercepted, blocked from reaching the User, and the
        Executor is told to re-submit it in Decision_Request form (Property 18).
        This is unconditional: the Executor must never address the User directly.
        """
        return InterceptResult(
            intercepted=True,
            delivered_to_user=False,
            message=(
                "Executor queries aimed at the User are intercepted and never "
                "delivered directly; re-submit this as a structured Decision_Request "
                "(current objective, completed work, decision to make, options A/B/C "
                "with evidence, cost & duration, reversibility, main uncertainty, "
                "recommended choice, and what happens if postponed) so the Supervisor "
                "can triage it (R6.5/R25.1)"
            ),
            raw_query=raw_query,
        )

    # ------------------------------------------------------------------
    # 14.7 - Supervisor_Decision validation + application (R7.6/R5.3/R7.7)
    # ------------------------------------------------------------------
    def apply_supervisor_decision(
        self,
        supervisor_decision: SupervisorDecision | Mapping[str, Any],
        *,
        task_id: str | None = None,
        correlation_id: str | None = None,
        causation_id: str | None = None,
        session_id: str | None = None,
    ) -> ApplyResult:
        """Validate a Supervisor_Decision, then apply + record, or reject (R7.6/R5.3/R7.7).

        R7.6 checks every R7.1 field is present; an incomplete decision is
        rejected and the Executor is **not** resumed on it (Property 5). A
        complete decision is recorded to the Decision_Ledger together with its
        Triage, confidence and rationale (R7.7). For an ``AUTO_DECIDE`` decision
        the matching Directive is produced and the Executor resumed (R5.3); for
        ``ESCALATE_HUMAN`` the result flags the escalation (the deduplicating
        Escalation_Gateway routing itself is tasks 8/15).
        """
        validated, missing, error = self._validate_supervisor_decision(supervisor_decision)
        if validated is None:
            detail = (
                f"missing required field(s): {', '.join(missing)}"
                if missing
                else f"malformed Supervisor_Decision: {error}"
            )
            return ApplyResult(
                accepted=False,
                message=(
                    f"Supervisor_Decision rejected; the Executor is NOT resumed on it. "
                    f"{detail}. Supervisor must complete the fields and re-submit (R7.6)"
                ),
                missing_fields=tuple(missing),
            )

        triage = validated.triage
        corr = correlation_id or (f"sd:{task_id}" if task_id else f"sd:{uuid.uuid4().hex[:8]}")
        # R7.7: record the decision with Triage + confidence + rationale.
        event = self._append_event(
            _TRIAGE_EVENT_TYPE[triage],
            actor_type="supervisor",
            actor_id="supervisor",
            payload={
                "decision": validated.decision,
                "triage": triage.value,
                "confidence": validated.confidence,
                "rationale": validated.why,
                "missing_evidence": validated.missing_evidence,
                "required_validation": validated.required_validation,
                "escalate_to_human": validated.escalate_to_human,
            },
            task_id=task_id,
            correlation_id=corr,
            causation_id=causation_id,
        )
        if session_id is not None:
            self._run_log.record_supervisor_decision(session_id, validated)

        # R5.3: AUTO_DECIDE -> hand the Directive to the Executor and resume it.
        if triage is Triage.AUTO_DECIDE:
            directive = self._build_directive(validated)
            return ApplyResult(
                accepted=True,
                message="Supervisor_Decision AUTO_DECIDE applied; Directive handed to "
                "the Executor and execution resumed (R5.3)",
                triage=triage,
                resumed_executor=True,
                directive=directive,
                ledger_event=event,
            )
        if triage is Triage.ESCALATE_HUMAN:
            return ApplyResult(
                accepted=True,
                message="Supervisor_Decision recorded; Triage ESCALATE_HUMAN -> the "
                "decision is escalated to a Human and the Executor is not resumed (R7.5)",
                triage=triage,
                escalated=True,
                ledger_event=event,
            )
        # REQUEST_EVIDENCE: recorded; Executor is asked to supply evidence, not resumed.
        return ApplyResult(
            accepted=True,
            message="Supervisor_Decision recorded; Triage REQUEST_EVIDENCE -> the "
            "Executor must supply the missing evidence/validation before proceeding (R7.4)",
            triage=triage,
            ledger_event=event,
        )

    # ------------------------------------------------------------------
    # 14.1 - Cycle completion + loop (R5.4 / R5.6 / R5.7 / R24.1 / R5.10)
    # ------------------------------------------------------------------
    def complete_cycle(
        self,
        session: WorkSession,
        step: CycleStep | None = None,
        *,
        cycle_seq: int | None = None,
    ) -> CycleOutcome:
        """Record a completed Cycle to the Run_Log + checkpoint atomically (R5.4/R24.1).

        Writes the Cycle's Decision_Request, Supervisor_Decision and a Cycle
        marker to the Run_Log (R5.4), increments the completed-Cycle count and
        writes an atomic checkpoint of the new session state, the Cycle's events
        and the current Artifact (R24.1). When the Iteration_Limit is reached the
        session is paused and set to the awaiting-human state (R5.7); otherwise
        the loop is told to continue (R5.6).

        A Run_Log write failure pauses the Work_Session, retains the
        already-written records and returns an error (R5.10 / R22.6); a
        checkpoint write failure likewise pauses the session and returns an error
        while leaving the previous checkpoint intact (R24.2).
        """
        step = step or CycleStep()
        seq = cycle_seq if cycle_seq is not None else session.completed_cycles

        # R5.4: record the Cycle's request/decision/marker to the Run_Log first,
        # reusing the Run_Log write-failure handling (R5.10 / R22.6).
        try:
            if step.decision_request is not None:
                self._run_log.record_decision_request(
                    session.session_id, step.decision_request
                )
            if step.supervisor_decision is not None:
                self._run_log.record_supervisor_decision(
                    session.session_id, step.supervisor_decision
                )
            self._run_log.record_cycle(
                session.session_id, content=step.run_log_note
            )
        except RunLogWriteError as exc:
            # R5.10: session already paused by the Run_Log writer; surface error.
            paused = self.get_session(session.session_id) or session
            return CycleOutcome(
                ok=False,
                session=paused,
                should_continue=False,
                paused=True,
                reason="run_log_write_failed",
                error=str(exc),
            )

        # Compute the post-Cycle session state. R5.7: pausing-at-limit decision.
        new_completed = session.completed_cycles + 1
        reached_limit = new_completed >= session.iteration_limit
        new_status = _NEEDS_HUMAN if reached_limit else _RUNNING
        new_session = session.model_copy(
            update={"completed_cycles": new_completed, "status": new_status}
        )

        # R24.1: atomic checkpoint of the new session + events + artifact.
        try:
            checkpoint = self._checkpoints.commit_cycle(
                session=new_session,
                cycle_seq=seq,
                events=tuple(step.events),
                artifact=step.artifact,
            )
        except CheckpointWriteError as exc:
            paused = self._pause_session(session, reason="checkpoint_write_failed")
            return CycleOutcome(
                ok=False,
                session=paused,
                should_continue=False,
                paused=True,
                reason="checkpoint_write_failed",
                error=str(exc),
            )

        # Record the state transition + refresh progress (R22.3 / R22.4).
        if new_status != session.status:
            self._run_log.record_state_change(
                session.session_id,
                prev_state=session.status,
                new_state=new_status,
                role_source="control_plane",
            )
        self._run_log.update_progress(
            session.session_id,
            cycle_seq=new_completed,
            active_role=ACTIVE_ROLE_EXECUTOR,
            task_state=new_status,
        )

        return CycleOutcome(
            ok=True,
            session=new_session,
            # R5.6: continue only while still RUNNING (i.e. limit not reached).
            should_continue=not reached_limit,
            paused=reached_limit,
            reason="iteration_limit_reached" if reached_limit else None,
            checkpoint_id=checkpoint.checkpoint_id,
        )

    def run_cycles(
        self,
        session: WorkSession,
        cycle_step: Callable[[WorkSession, int], CycleStep],
        *,
        stop_requested: Callable[[], bool] | None = None,
        max_cycles: int | None = None,
    ) -> WorkSession:
        """Drive the work loop until limit / stop / pause (R5.6 / R5.7).

        While the session is ``RUNNING``, the completed-Cycle count is below the
        Iteration_Limit and no stop has been requested, the loop obtains the next
        Cycle's content from ``cycle_step`` and records it via
        :meth:`complete_cycle` (R5.6). When the Iteration_Limit is reached the
        session is paused into the awaiting-human state (R5.7). A cooperative
        stop request pauses the session at the Cycle boundary (R21.1), reusing
        the :class:`HumanControl` stop transition when one is configured.

        ``cycle_step`` is a deterministic callable ``(session, next_seq) ->
        CycleStep``; in production it drives the Executor / Supervisor / Verifier
        through their wrappers. The Orchestrator itself performs no AI call.
        ``max_cycles`` optionally bounds how many Cycles this invocation runs
        (the durable Iteration_Limit always still applies).
        """
        ran = 0
        while True:
            if session.status != _RUNNING:
                break
            if max_cycles is not None and ran >= max_cycles:
                break
            if session.completed_cycles >= session.iteration_limit:
                # Defensive: a session at the limit should already be paused, but
                # honour R5.7 if entered here directly.
                session = self._pause_session(
                    session, reason="iteration_limit_reached", status=_NEEDS_HUMAN
                )
                break
            if self._stop_pending(session.session_id, stop_requested):
                # R21.1: cooperative stop at the Cycle boundary (never mid-Cycle).
                session = self._apply_cooperative_stop(session)
                break

            step = cycle_step(session, session.completed_cycles)
            outcome = self.complete_cycle(session, step)
            session = outcome.session
            ran += 1
            if not outcome.ok or not outcome.should_continue:
                break
        return session

    # ------------------------------------------------------------------
    # Session row helpers (reuse the work_sessions table; no DDL)
    # ------------------------------------------------------------------
    def get_session(self, session_id: str) -> WorkSession | None:
        """Read the current Work_Session row, or ``None`` if absent."""
        row = self._conn.execute(
            """
            SELECT session_id, project_id, status, completed_cycles, iteration_limit
            FROM work_sessions WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return WorkSession(
            session_id=row["session_id"],
            project_id=row["project_id"],
            status=row["status"],
            completed_cycles=row["completed_cycles"],
            iteration_limit=row["iteration_limit"],
        )

    def _find_running_session(self, project_id: str) -> WorkSession | None:
        row = self._conn.execute(
            """
            SELECT session_id, project_id, status, completed_cycles, iteration_limit
            FROM work_sessions WHERE project_id = ? AND status = ?
            ORDER BY rowid ASC LIMIT 1
            """,
            (project_id, _RUNNING),
        ).fetchone()
        if row is None:
            return None
        return WorkSession(
            session_id=row["session_id"],
            project_id=row["project_id"],
            status=row["status"],
            completed_cycles=row["completed_cycles"],
            iteration_limit=row["iteration_limit"],
        )

    def _project_iteration_limit(self, project_id: str) -> int | None:
        row = self._conn.execute(
            "SELECT iteration_limit FROM projects WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        return int(row["iteration_limit"]) if row is not None else None

    def _insert_session(self, session: WorkSession) -> None:
        self._conn.execute(
            """
            INSERT INTO work_sessions
                (session_id, project_id, status, completed_cycles, iteration_limit, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session.session_id,
                session.project_id,
                session.status,
                session.completed_cycles,
                session.iteration_limit,
                _now().isoformat(timespec="milliseconds"),
            ),
        )
        self._conn.commit()

    def _set_status(self, session: WorkSession, new_status: str) -> WorkSession:
        self._conn.execute(
            "UPDATE work_sessions SET status = ?, updated_at = ? WHERE session_id = ?",
            (new_status, _now().isoformat(timespec="milliseconds"), session.session_id),
        )
        self._conn.commit()
        return session.model_copy(update={"status": new_status})

    def _pause_session(
        self,
        session: WorkSession,
        *,
        reason: str,
        status: str = _PAUSED,
    ) -> WorkSession:
        updated = self._set_status(session, status)
        self._run_log.record_state_change(
            session.session_id,
            prev_state=session.status,
            new_state=status,
            role_source="control_plane",
            content=reason,
        )
        return updated

    def _apply_cooperative_stop(self, session: WorkSession) -> WorkSession:
        """Pause the session for a cooperative stop, reusing HumanControl (R21.1)."""
        if self._human_control is not None:
            result = self._human_control.stop(session.session_id)
            status = getattr(result, "status", _PAUSED)
            return session.model_copy(update={"status": status})
        return self._pause_session(session, reason="cooperative_stop")

    def _stop_pending(
        self, session_id: str, stop_requested: Callable[[], bool] | None
    ) -> bool:
        if stop_requested is not None and stop_requested():
            return True
        if self._human_control is not None:
            return bool(self._human_control.is_stop_requested(session_id))
        return False

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_decision_request(
        value: DecisionRequest | Mapping[str, Any],
    ) -> tuple[DecisionRequest | None, list[str], str | None]:
        if isinstance(value, DecisionRequest):
            return value, [], None
        if not isinstance(value, Mapping):
            return None, [], f"expected a DecisionRequest or mapping, got {type(value).__name__}"
        missing = [
            f for f in DECISION_REQUEST_REQUIRED_FIELDS
            if value.get(f) is None
        ]
        if missing:
            return None, missing, None
        try:
            return DecisionRequest(**dict(value)), [], None
        except ValidationError as exc:
            return None, [], str(exc)

    @staticmethod
    def _validate_supervisor_decision(
        value: SupervisorDecision | Mapping[str, Any],
    ) -> tuple[SupervisorDecision | None, list[str], str | None]:
        if isinstance(value, SupervisorDecision):
            return value, [], None
        if not isinstance(value, Mapping):
            return None, [], f"expected a SupervisorDecision or mapping, got {type(value).__name__}"
        missing = [
            f for f in SUPERVISOR_DECISION_REQUIRED_FIELDS
            if value.get(f) is None
        ]
        if missing:
            return None, missing, None
        try:
            return SupervisorDecision(**dict(value)), [], None
        except ValidationError as exc:
            return None, [], str(exc)

    @staticmethod
    def _build_directive(decision: SupervisorDecision) -> str:
        """Turn an AUTO_DECIDE Supervisor_Decision into an Executor Directive (R5.3)."""
        allowed = ", ".join(decision.allowed_actions) if decision.allowed_actions else "(none specified)"
        forbidden = (
            ", ".join(decision.forbidden_shortcuts)
            if decision.forbidden_shortcuts
            else "(none specified)"
        )
        return (
            f"Directive (AUTO_DECIDE): {decision.decision}. "
            f"Rationale: {decision.why}. "
            f"Allowed actions: {allowed}. Forbidden shortcuts: {forbidden}."
        )

    # ------------------------------------------------------------------
    # Event append helper
    # ------------------------------------------------------------------
    def _append_event(
        self,
        event_type: EventType,
        *,
        actor_type: str,
        actor_id: str,
        payload: dict,
        task_id: str | None,
        correlation_id: str,
        causation_id: str | None,
    ) -> Event:
        event = Event(
            event_id=uuid.uuid4().hex,
            project_id=self._project_id,
            task_id=task_id,
            event_type=event_type,
            payload_json=payload,
            created_at=_now(),
            actor_type=actor_type,  # type: ignore[arg-type]
            actor_id=actor_id,
            constitution_version=self._constitution_version,
            correlation_id=correlation_id,
            causation_id=causation_id,
        )
        return self._events.append(event)
