"""Human-in-the-loop intervention & control (spec task 22.1, Requirement 21).

This module is **pure deterministic control-plane logic**: it performs no AI
calls, imports no Provider SDK, and makes no semantic judgement. It realises
design.md ``Orchestrator.stop / resume / add_human_directive`` plus the
Intervention_Point confirmation flow, and enforces Requirement 21 end to end.

What Requirement 21 demands (and this module enforces):

* **R21.1 - cooperative stop.** A stop request against a *running* Work_Session
  pauses it at the next safe Cycle boundary (never mid-Cycle): the status is set
  to ``PAUSED`` and a paused notification is returned. The "within 5 seconds
  after the current Cycle completes" timing is a property of the Orchestrator
  loop, which checks :meth:`HumanControl.is_stop_requested` / the session status
  at each Cycle boundary; :meth:`HumanControl.stop` performs the deterministic
  state transition that the loop observes.
* **R21.2 - illegal stop rejected.** A stop request against a non-running
  session is rejected, the current status is left unchanged, and a structured
  error is returned.
* **R21.3 - paused-state observation.** While paused, the user may view the
  Run_Log, the four Ledger projections and the current Artifact. These reuse the
  canonical :class:`RunLog` / :class:`LedgerProjection` / :class:`ArtifactRepository`.
* **R21.4 - paused-state intervention.** While paused, the user may edit the
  Artifact (a new version) and add a human Directive (1-10000 chars) to the
  Project context. The Directive is appended to the unified event stream as a
  ``HUMAN_DIRECTIVE_ADDED`` event (durable, append-only, replayable; Req 33).
* **R21.5 - invalid Directive rejected.** An empty or over-length (>10000)
  Directive is rejected, the existing Project context is left unchanged (no
  event appended), and a structured "invalid input" error is returned.
* **R21.6 - resume from the pause point.** A resume request against a *paused*
  session continues subsequent Cycles from the pause point: the resume point is
  the latest complete checkpoint, so execution continues from the *next* Cycle
  without repeating already-completed Cycles (R24.6). Status is set to
  ``RUNNING``.
* **R21.7 - illegal resume rejected.** A resume request against a non-paused
  session is rejected, the status is left unchanged, and a structured error is
  returned.
* **R21.8 - Intervention_Point confirmation.** When the Orchestrator reaches an
  Intervention_Point for which the user enabled human confirmation, the
  Work_Session is paused (status ``PAUSED``) and waits for the user's
  confirmation before continuing.

Interface boundaries (reuse, never re-implement):

* **Work_Session state** lives in the ``work_sessions`` table; this module reads
  / updates the status row directly and never issues DDL.
* **Resume point** is resolved from the canonical
  :class:`~dual_ai_orchestrator.persistence.checkpoint_store.CheckpointStore`
  (latest ``is_complete=1`` checkpoint), so resume never repeats a persisted
  Cycle (R24.6).
* **State changes** are recorded through the canonical :class:`RunLog`
  (R22.4) so the audit trail stays consistent with the rest of the platform.
* **Directives** are appended through the canonical :class:`EventStore`
  (append-only, Req 33).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from dual_ai_orchestrator.common.models import (
    Artifact,
    Event,
    EventType,
    WorkSession,
)
from dual_ai_orchestrator.persistence.artifact_repository import (
    ArtifactRepository,
    ArtifactSaveError,
)
from dual_ai_orchestrator.persistence.checkpoint_store import CheckpointStore
from dual_ai_orchestrator.persistence.event_store import EventStore, EventWriteError
from dual_ai_orchestrator.persistence.ledger_projection import (
    LedgerEntry,
    LedgerProjection,
    LedgerType,
)
from dual_ai_orchestrator.persistence.run_log import RunLog

__all__ = [
    "DIRECTIVE_MIN_LEN",
    "DIRECTIVE_MAX_LEN",
    "HumanControlError",
    "SessionNotFoundError",
    "ControlErrorCode",
    "StopResult",
    "ResumeResult",
    "DirectiveResult",
    "ArtifactEditResult",
    "InterventionResult",
    "ConfirmationResult",
    "HumanControl",
]

# R21.4 / R21.5: human Directive length bounds (inclusive).
DIRECTIVE_MIN_LEN = 1
DIRECTIVE_MAX_LEN = 10000

# WorkSession.status literals (mirror common.models.WorkSession).
_RUNNING = "RUNNING"
_PAUSED = "PAUSED"
_NEEDS_HUMAN = "NEEDS_HUMAN"
_COMPLETED = "COMPLETED"


class ControlErrorCode(str, Enum):
    """Stable, machine-readable reason for a rejected control request."""

    SESSION_NOT_FOUND = "session_not_found"
    NOT_RUNNING = "not_running"  # R21.2 illegal stop
    NOT_PAUSED = "not_paused"  # R21.7 illegal resume / R21.3-4 paused-only ops
    INVALID_DIRECTIVE = "invalid_directive"  # R21.5
    ARTIFACT_NOT_FOUND = "artifact_not_found"
    SAVE_FAILED = "save_failed"


class HumanControlError(RuntimeError):
    """Base error for the human-control surface."""


class SessionNotFoundError(HumanControlError):
    """Raised when a control request targets an unknown Work_Session."""


# ---------------------------------------------------------------------------
# Structured results (no raw exceptions leak for expected rejections)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StopResult:
    """Outcome of a stop request (R21.1 / R21.2).

    On success ``ok`` is ``True`` and ``status`` is ``PAUSED`` (the paused
    notification). On rejection ``ok`` is ``False``, ``status`` is the unchanged
    current status and ``error_code`` names why.
    """

    ok: bool
    session_id: str
    status: str
    message: str
    error_code: ControlErrorCode | None = None


@dataclass(frozen=True, slots=True)
class ResumeResult:
    """Outcome of a resume request (R21.6 / R21.7 / R24.6).

    On success ``ok`` is ``True``, ``status`` is ``RUNNING``,
    ``resume_from_cycle`` is the latest persisted Cycle sequence (the pause
    point) and ``next_cycle`` is the first Cycle to execute next (never a
    repeat of a completed Cycle). On rejection ``ok`` is ``False`` and the
    status is unchanged.
    """

    ok: bool
    session_id: str
    status: str
    message: str
    resume_from_cycle: int | None = None
    next_cycle: int | None = None
    error_code: ControlErrorCode | None = None


@dataclass(frozen=True, slots=True)
class DirectiveResult:
    """Outcome of adding a human Directive (R21.4 / R21.5)."""

    ok: bool
    session_id: str
    message: str
    directive_id: str | None = None
    event_id: str | None = None
    error_code: ControlErrorCode | None = None


@dataclass(frozen=True, slots=True)
class ArtifactEditResult:
    """Outcome of editing an Artifact while paused (R21.4)."""

    ok: bool
    session_id: str
    message: str
    artifact: Artifact | None = None
    error_code: ControlErrorCode | None = None


@dataclass(frozen=True, slots=True)
class InterventionResult:
    """Outcome of reaching an Intervention_Point (R21.8).

    ``paused`` is ``True`` when the Work_Session was paused awaiting human
    confirmation; ``awaiting_confirmation`` mirrors that. When the point does
    not require confirmation, both are ``False`` and the Orchestrator may
    continue.
    """

    session_id: str
    point_id: str
    paused: bool
    awaiting_confirmation: bool
    status: str
    message: str


@dataclass(frozen=True, slots=True)
class ConfirmationResult:
    """Outcome of confirming an Intervention_Point (R21.8)."""

    ok: bool
    session_id: str
    point_id: str
    status: str
    message: str
    error_code: ControlErrorCode | None = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Human control surface
# ---------------------------------------------------------------------------


class HumanControl:
    """Deterministic human-in-the-loop control for a Work_Session (Req 21).

    The caller owns the :class:`sqlite3.Connection` lifecycle; this class never
    opens, closes or migrates it, and issues no DDL. All persistence reuses the
    canonical repositories (Run_Log, EventStore, CheckpointStore,
    ArtifactRepository, LedgerProjection).

    Parameters
    ----------
    conn:
        An open connection with the schema applied.
    confirm_required_points:
        Optional initial set of Intervention_Point ids for which human
        confirmation is enabled (R21.8). Can be changed at runtime via
        :meth:`enable_confirmation` / :meth:`disable_confirmation`.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        confirm_required_points: set[str] | None = None,
    ) -> None:
        self._conn = conn
        self._run_log = RunLog(conn)
        self._events = EventStore(conn)
        self._checkpoints = CheckpointStore(conn)
        self._artifacts = ArtifactRepository(conn)
        self._ledgers = LedgerProjection(conn)
        # Intervention_Point ids that require human confirmation (R21.8).
        self._confirm_required: set[str] = set(confirm_required_points or ())
        # Sessions with an outstanding stop request not yet applied at a Cycle
        # boundary (R21.1 cooperative-stop marker for the Orchestrator loop).
        self._stop_requested: set[str] = set()
        # Pending Intervention_Point confirmations: session_id -> point_id.
        self._pending_confirmation: dict[str, str] = {}

    # -- session state access ------------------------------------------------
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

    def _require_session(self, session_id: str) -> WorkSession:
        session = self.get_session(session_id)
        if session is None:
            raise SessionNotFoundError(f"Work_Session not found: {session_id!r}")
        return session

    def _set_status(
        self, session: WorkSession, new_status: str, *, role_source: str = "human"
    ) -> WorkSession:
        """Persist a status transition + record it in the Run_Log (R22.4)."""
        prev = session.status
        self._conn.execute(
            "UPDATE work_sessions SET status = ?, updated_at = ? WHERE session_id = ?",
            (new_status, _now().isoformat(timespec="milliseconds"), session.session_id),
        )
        self._conn.commit()
        self._run_log.record_state_change(
            session.session_id,
            prev_state=prev,
            new_state=new_status,
            role_source=role_source,
        )
        return session.model_copy(update={"status": new_status})

    # -- R21.1 / R21.2: stop -------------------------------------------------
    def request_stop(self, session_id: str) -> bool:
        """Register a cooperative stop request for the Orchestrator loop (R21.1).

        Sets a marker the loop checks at each Cycle boundary (so a Cycle in
        progress is never interrupted mid-way). Returns ``True`` if the session
        is running and the request was registered, ``False`` otherwise.
        """
        session = self._require_session(session_id)
        if session.status != _RUNNING:
            return False
        self._stop_requested.add(session_id)
        return True

    def is_stop_requested(self, session_id: str) -> bool:
        """Whether a cooperative stop is pending for ``session_id`` (R21.1)."""
        return session_id in self._stop_requested

    def stop(self, session_id: str) -> StopResult:
        """Stop a running Work_Session at the Cycle boundary (R21.1 / R21.2).

        If the session is running, it is paused (status ``PAUSED``) and a paused
        notification is returned. This is the deterministic transition the
        Orchestrator loop applies once the current Cycle has completed (within
        the 5-second budget of R21.1), so the pause never interrupts a Cycle
        mid-way. If the session is not running, the request is rejected, the
        status is left unchanged and a structured error is returned (R21.2).
        """
        session = self._require_session(session_id)
        if session.status != _RUNNING:
            return StopResult(
                ok=False,
                session_id=session_id,
                status=session.status,
                message=(
                    f"cannot stop Work_Session in status {session.status!r}; "
                    "only a RUNNING session can be stopped (R21.2)"
                ),
                error_code=ControlErrorCode.NOT_RUNNING,
            )
        updated = self._set_status(session, _PAUSED)
        self._stop_requested.discard(session_id)
        return StopResult(
            ok=True,
            session_id=session_id,
            status=updated.status,
            message="Work_Session paused after the current Cycle (R21.1)",
        )

    # -- R21.6 / R21.7 / R24.6: resume --------------------------------------
    def resume(self, session_id: str) -> ResumeResult:
        """Resume a paused Work_Session from its pause point (R21.6 / R21.7).

        If the session is paused, execution continues from the pause point: the
        resume point is the latest complete checkpoint, so the next Cycle to run
        is the one *after* the last persisted Cycle - already-completed Cycles
        are never repeated (R24.6). The status is set to ``RUNNING``. If the
        session is not paused, the request is rejected and the status is left
        unchanged (R21.7).
        """
        session = self._require_session(session_id)
        if session.status != _PAUSED:
            return ResumeResult(
                ok=False,
                session_id=session_id,
                status=session.status,
                message=(
                    f"cannot resume Work_Session in status {session.status!r}; "
                    "only a PAUSED session can be resumed (R21.7)"
                ),
                error_code=ControlErrorCode.NOT_PAUSED,
            )
        # R24.6: resume from the latest complete checkpoint; continue from the
        # NEXT Cycle so no completed Cycle is repeated.
        checkpoint = self._checkpoints.load_latest_checkpoint(session_id)
        if checkpoint is not None:
            resume_from = checkpoint.cycle_seq
        else:
            # No checkpoint yet: the pause point is the session's completed count.
            resume_from = session.completed_cycles
        next_cycle = resume_from + 1

        updated = self._set_status(session, _RUNNING)
        # Resuming clears any outstanding cooperative stop / confirmation.
        self._stop_requested.discard(session_id)
        self._pending_confirmation.pop(session_id, None)
        return ResumeResult(
            ok=True,
            session_id=session_id,
            status=updated.status,
            message=(
                f"Work_Session resumed from Cycle {resume_from}; "
                f"continuing at Cycle {next_cycle} (R21.6/R24.6)"
            ),
            resume_from_cycle=resume_from,
            next_cycle=next_cycle,
        )

    # -- R21.3: paused-state observation ------------------------------------
    def view_run_log(
        self,
        session_id: str,
        *,
        role_source: str | None = None,
        entry_type: str | None = None,
        start_ms: datetime | str | None = None,
        end_ms: datetime | str | None = None,
    ) -> list[dict]:
        """View the Run_Log while paused (R21.3).

        Only permitted while the Work_Session is paused; otherwise raises
        :class:`HumanControlError`. Reuses :meth:`RunLog.query`.
        """
        self._require_paused(session_id)
        return self._run_log.query(
            session_id=session_id,
            role_source=role_source,
            entry_type=entry_type,
            start_ms=start_ms,
            end_ms=end_ms,
        )

    def view_ledgers(self, session_id: str) -> dict[LedgerType, list[LedgerEntry]]:
        """View all four Ledger projections for the project while paused (R21.3).

        Only permitted while the Work_Session is paused. Reuses
        :meth:`LedgerProjection.project`, scoped to the session's project.
        """
        session = self._require_paused(session_id)
        return {
            ledger: self._ledgers.project(ledger, project_id=session.project_id)
            for ledger in LedgerType
        }

    def view_current_artifact(self, session_id: str, artifact_id: str) -> Artifact | None:
        """View the current (latest) version of an Artifact while paused (R21.3)."""
        self._require_paused(session_id)
        return self._artifacts.get_latest(artifact_id)

    # -- R21.4: edit Artifact ------------------------------------------------
    def edit_artifact(
        self,
        session_id: str,
        artifact_id: str,
        content: str,
        *,
        cycle_seq: int | None = None,
    ) -> ArtifactEditResult:
        """Edit an Artifact while paused, persisting a new version (R21.4).

        Only permitted while the Work_Session is paused. The edit is saved as a
        new monotonic version via :meth:`ArtifactRepository.save`. A storage
        failure is reported as a structured ``save_failed`` result and the
        previous version is preserved (R23.6).
        """
        self._require_paused(session_id)
        try:
            artifact = self._artifacts.save(
                artifact_id, content, cycle_seq=cycle_seq
            )
        except ArtifactSaveError as exc:
            return ArtifactEditResult(
                ok=False,
                session_id=session_id,
                message=f"failed to save Artifact {artifact_id!r}: {exc}",
                error_code=ControlErrorCode.SAVE_FAILED,
            )
        return ArtifactEditResult(
            ok=True,
            session_id=session_id,
            message=(
                f"Artifact {artifact_id!r} edited; saved version {artifact.version}"
            ),
            artifact=artifact,
        )

    # -- R21.4 / R21.5: add human Directive ---------------------------------
    def add_human_directive(
        self,
        session_id: str,
        text: str,
        *,
        actor_id: str = "human",
        constitution_version: int = 1,
    ) -> DirectiveResult:
        """Add a human Directive to the Project context while paused (R21.4/R21.5).

        Validates the Directive length is within ``[1, 10000]`` characters
        (R21.4). An empty or over-length Directive is rejected, no event is
        appended (the existing Project context is left unchanged) and a
        structured ``invalid_directive`` error is returned (R21.5).

        On success the Directive is appended to the unified event stream as a
        ``HUMAN_DIRECTIVE_ADDED`` event (durable, append-only, replayable;
        Req 33) and the new event id is returned.
        """
        session = self._require_paused(session_id)

        # R21.5: validate length BEFORE any state change; reject without touching
        # the Project context.
        if not isinstance(text, str) or not (
            DIRECTIVE_MIN_LEN <= len(text) <= DIRECTIVE_MAX_LEN
        ):
            length = len(text) if isinstance(text, str) else "n/a"
            return DirectiveResult(
                ok=False,
                session_id=session_id,
                message=(
                    f"invalid human Directive (length={length}); must be "
                    f"{DIRECTIVE_MIN_LEN}-{DIRECTIVE_MAX_LEN} characters (R21.5)"
                ),
                error_code=ControlErrorCode.INVALID_DIRECTIVE,
            )

        directive_id = uuid.uuid4().hex
        event = Event(
            event_id=uuid.uuid4().hex,
            project_id=session.project_id,
            task_id=None,
            event_type=EventType.HUMAN_DIRECTIVE_ADDED,
            payload_json={
                "directive_id": directive_id,
                "session_id": session_id,
                "text": text,
            },
            created_at=_now(),
            actor_type="human",
            actor_id=actor_id,
            constitution_version=constitution_version,
            correlation_id=session_id,
            causation_id=None,
        )
        try:
            self._events.append(event)
        except EventWriteError as exc:
            # Append failed -> context unchanged; surface as a save failure.
            return DirectiveResult(
                ok=False,
                session_id=session_id,
                message=f"failed to persist human Directive: {exc}",
                error_code=ControlErrorCode.SAVE_FAILED,
            )
        return DirectiveResult(
            ok=True,
            session_id=session_id,
            message="human Directive added to the Project context (R21.4)",
            directive_id=directive_id,
            event_id=event.event_id,
        )

    def list_human_directives(self, project_id: str) -> list[dict]:
        """Return the Project's human Directives in append order (R21.4).

        Projects the ``HUMAN_DIRECTIVE_ADDED`` events for the project from the
        unified event stream; this is the durable "Project context" of added
        Directives.
        """
        events = self._events.query(
            event_type=EventType.HUMAN_DIRECTIVE_ADDED, project_id=project_id
        )
        return [
            {
                "directive_id": e.payload_json.get("directive_id"),
                "session_id": e.payload_json.get("session_id"),
                "text": e.payload_json.get("text"),
                "created_at": e.created_at.isoformat(timespec="milliseconds"),
                "event_id": e.event_id,
            }
            for e in events
        ]

    # -- R21.8: Intervention_Point confirmation -----------------------------
    def enable_confirmation(self, point_id: str) -> None:
        """Enable human confirmation for an Intervention_Point (R21.8)."""
        self._confirm_required.add(point_id)

    def disable_confirmation(self, point_id: str) -> None:
        """Disable human confirmation for an Intervention_Point (R21.8)."""
        self._confirm_required.discard(point_id)

    def requires_confirmation(self, point_id: str) -> bool:
        """Whether an Intervention_Point requires human confirmation (R21.8)."""
        return point_id in self._confirm_required

    def reach_intervention_point(
        self, session_id: str, point_id: str
    ) -> InterventionResult:
        """Handle the Orchestrator reaching an Intervention_Point (R21.8).

        When confirmation is enabled for ``point_id``, the Work_Session is paused
        (status ``PAUSED``) and marked as awaiting the user's confirmation; the
        Orchestrator must not continue until :meth:`confirm_intervention_point`
        is called. When confirmation is not enabled, nothing is paused and the
        Orchestrator may continue.
        """
        session = self._require_session(session_id)
        if not self.requires_confirmation(point_id):
            return InterventionResult(
                session_id=session_id,
                point_id=point_id,
                paused=False,
                awaiting_confirmation=False,
                status=session.status,
                message=(
                    f"Intervention_Point {point_id!r} does not require "
                    "confirmation; continuing"
                ),
            )
        # Pause and wait for confirmation (R21.8). Idempotent if already paused.
        if session.status == _RUNNING:
            session = self._set_status(session, _PAUSED, role_source="control_plane")
        self._pending_confirmation[session_id] = point_id
        self._stop_requested.discard(session_id)
        return InterventionResult(
            session_id=session_id,
            point_id=point_id,
            paused=True,
            awaiting_confirmation=True,
            status=session.status,
            message=(
                f"reached Intervention_Point {point_id!r}; paused and awaiting "
                "user confirmation (R21.8)"
            ),
        )

    def is_awaiting_confirmation(self, session_id: str) -> bool:
        """Whether ``session_id`` is paused awaiting an Intervention confirmation."""
        return session_id in self._pending_confirmation

    def pending_confirmation_point(self, session_id: str) -> str | None:
        """The Intervention_Point id awaiting confirmation, or ``None``."""
        return self._pending_confirmation.get(session_id)

    def confirm_intervention_point(
        self, session_id: str, point_id: str
    ) -> ConfirmationResult:
        """Record the user's confirmation and continue past the point (R21.8).

        Clears the pending confirmation and resumes the Work_Session (status
        ``RUNNING``) so the Orchestrator may continue. Rejected if there is no
        pending confirmation for ``point_id`` on this session.
        """
        session = self._require_session(session_id)
        pending = self._pending_confirmation.get(session_id)
        if pending is None or pending != point_id:
            return ConfirmationResult(
                ok=False,
                session_id=session_id,
                point_id=point_id,
                status=session.status,
                message=(
                    f"no pending confirmation for Intervention_Point {point_id!r} "
                    f"on session {session_id!r}"
                ),
                error_code=ControlErrorCode.NOT_PAUSED,
            )
        self._pending_confirmation.pop(session_id, None)
        if session.status == _PAUSED:
            session = self._set_status(session, _RUNNING, role_source="human")
        return ConfirmationResult(
            ok=True,
            session_id=session_id,
            point_id=point_id,
            status=session.status,
            message=(
                f"Intervention_Point {point_id!r} confirmed; continuing (R21.8)"
            ),
        )

    # -- internals -----------------------------------------------------------
    def _require_paused(self, session_id: str) -> WorkSession:
        """Return the session iff paused, else raise (R21.3 / R21.4 gate)."""
        session = self._require_session(session_id)
        if session.status != _PAUSED:
            raise HumanControlError(
                f"operation only permitted while the Work_Session is PAUSED; "
                f"current status is {session.status!r} (R21.3/R21.4)"
            )
        return session
