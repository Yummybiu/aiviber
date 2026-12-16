"""Hallucination_Flag lifecycle + correction tracking (spec task 17.5, Req 10).

This deterministic cognitive-plane component owns the *lifecycle* of a
:class:`~dual_ai_orchestrator.common.models.HallucinationFlag` once a Supervisor
or Verifier has raised it. It performs no AI call and imports no Provider SDK;
it reuses the append-only :class:`EventStore` (Decision_Ledger projection) and
the :class:`RunLog`.

Responsibilities (Requirement 10):

* **R10.2 - record on both surfaces.** :meth:`record_flag` writes the flag to the
  Run_Log *and* appends a ``HALLUCINATION_FLAGGED`` event (which projects into
  the Decision_Ledger). Both carry the flagged content's reference position,
  source identity and the millisecond generation time.
* **R10.6 - write-failure handling (load-bearing).** The Run_Log write happens
  **first**. If it fails the flag is kept *unresolved*, a distinct write-failure
  marker flag is produced, the content is **never** treated as corrected, and no
  ``HALLUCINATION_FLAGGED`` event is appended (the Decision_Ledger does not claim
  a record that the Run_Log could not hold). The originating
  :class:`RunLogWriteError` (which already paused the Work_Session) is surfaced.
* **R10.3 - corrective directives.** :meth:`build_correction_instructions`
  returns, for every currently unresolved flag, a corrective instruction the
  Orchestrator must fold into the next Directive so the Executor fixes the
  flagged content.
* **R10.5 - escalate after 3 responded corrections.** :meth:`register_correction`
  records that the Executor responded to a correction for a flag (incrementing
  its responded-correction count). :meth:`note_reflag` records that the same
  content was flagged again. When the same content has been flagged again after
  3 corrections the Executor has already responded to, :meth:`should_escalate`
  is ``True`` and :meth:`escalate_persistent_flag` pauses the Work_Session, marks
  the content as needs-human and records the event to the Run_Log.

The tracker holds the per-flag bookkeeping (responded-correction counts, reflag
state, resolution) in memory keyed by ``flagged_content_ref``; the durable record
of every flag and escalation lives in the Run_Log and the event stream.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from dual_ai_orchestrator.common.models import (
    Event,
    EventType,
    HallucinationFlag,
)
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.persistence.run_log import RunLog, RunLogWriteError

__all__ = [
    "PERSISTENT_FLAG_CORRECTION_LIMIT",
    "FlagRecordResult",
    "FlagState",
    "HallucinationTracker",
]

#: R10.5 - after the same flagged content has been corrected this many times
#: (each correction responded to by the Executor) and is *still* re-flagged, the
#: Work_Session is paused and the content is marked for human intervention.
PERSISTENT_FLAG_CORRECTION_LIMIT = 3

#: ``role_source`` recorded for the control-plane escalation Run_Log entry.
_CONTROL_PLANE = "control_plane"


@dataclass
class FlagState:
    """In-memory lifecycle bookkeeping for one flagged content reference (R10.5).

    Attributes
    ----------
    content_ref:
        The flagged content reference this state tracks.
    responded_corrections:
        Number of correction directives for this content that the Executor has
        already responded to (R10.5 counts only *responded* corrections).
    reflagged_after_corrections:
        ``True`` once the content has been flagged again after a correction was
        responded to - i.e. the latest flag post-dates the latest correction.
    resolved:
        ``True`` once the content is judged corrected. R10.6 forbids setting this
        while a Run_Log write for the flag failed.
    escalated:
        ``True`` once the persistent-flag escalation (R10.5) has fired.
    """

    content_ref: str
    responded_corrections: int = 0
    reflagged_after_corrections: bool = False
    resolved: bool = False
    escalated: bool = False


@dataclass(frozen=True)
class FlagRecordResult:
    """Outcome of recording a Hallucination_Flag (R10.2 / R10.6).

    Attributes
    ----------
    flag:
        The flag as recorded (unchanged on success).
    recorded:
        ``True`` when both the Run_Log entry and the ``HALLUCINATION_FLAGGED``
        event were written (R10.2). ``False`` on a Run_Log write failure (R10.6).
    run_log_entry_written:
        Whether the Run_Log entry was persisted.
    decision_event:
        The appended ``HALLUCINATION_FLAGGED`` event (Decision_Ledger), or
        ``None`` on a Run_Log write failure (no event is appended then, R10.6).
    write_failure_flag:
        On a Run_Log write failure, a distinct marker flag describing the failure
        (R10.6); ``None`` otherwise.
    """

    flag: HallucinationFlag
    recorded: bool
    run_log_entry_written: bool
    decision_event: Event | None = None
    write_failure_flag: HallucinationFlag | None = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _flag_payload(flag: HallucinationFlag, *, source_actor: str) -> dict:
    """Decision_Ledger payload for a flag (R10.2: ref position / source / time)."""
    return {
        "flag_id": flag.flag_id,
        # R10.2 reference position of the flagged content.
        "flagged_content_ref": flag.flagged_content_ref,
        # R10.2 the violated constraint / source identity.
        "violated_constraint_or_source": flag.violated_constraint_or_source,
        # R10.2 the source that raised the flag (supervisor / verifier).
        "source_actor": source_actor,
        # R10.2 flag generation time (millisecond precision in the event row).
        "created_at": flag.created_at.isoformat(timespec="milliseconds"),
        "resolved": flag.resolved,
        "correction_rounds": flag.correction_rounds,
    }


class HallucinationTracker:
    """Deterministic Hallucination_Flag lifecycle manager (Req 10).

    Parameters
    ----------
    event_store:
        Append-only event store; flags and escalations are appended here and
        project into the Decision_Ledger (R10.2).
    run_log:
        The Run_Log writer; flags and the persistent-flag escalation are recorded
        here (R10.2 / R10.5). Run_Log write failure handling drives R10.6.
    project_id / constitution_version:
        Provenance bound onto every appended event (R29.2).
    """

    def __init__(
        self,
        *,
        event_store: EventStore,
        run_log: RunLog,
        project_id: str,
        constitution_version: int = 1,
    ) -> None:
        self._events = event_store
        self._run_log = run_log
        self._project_id = project_id
        self._constitution_version = constitution_version
        self._states: dict[str, FlagState] = {}

    # -- state access --------------------------------------------------------
    def state_for(self, content_ref: str) -> FlagState:
        """Return (creating if needed) the lifecycle state for ``content_ref``."""
        state = self._states.get(content_ref)
        if state is None:
            state = FlagState(content_ref=content_ref)
            self._states[content_ref] = state
        return state

    def unresolved_flags(self) -> list[str]:
        """Content references with an unresolved, un-escalated flag (R10.3)."""
        return [
            ref
            for ref, st in self._states.items()
            if not st.resolved and not st.escalated
        ]

    # -- R10.2 / R10.6: record a flag ---------------------------------------
    def record_flag(
        self,
        flag: HallucinationFlag,
        *,
        session_id: str,
        source_actor: str = "supervisor",
        correlation_id: str | None = None,
        task_id: str | None = None,
        causation_id: str | None = None,
        ts_ms: str | None = None,
    ) -> FlagRecordResult:
        """Record a Hallucination_Flag to the Run_Log and Decision_Ledger (R10.2).

        The Run_Log write is attempted **first**. On success a
        ``HALLUCINATION_FLAGGED`` event is appended (projecting into the
        Decision_Ledger) and a tracking state is opened for the flagged content
        (left unresolved until a correction resolves it).

        On a Run_Log write failure (R10.6): the flag's content is kept
        **unresolved**, a distinct write-failure marker flag is produced, **no**
        ``HALLUCINATION_FLAGGED`` event is appended, and the
        :class:`RunLogWriteError` is re-raised (it has already paused the
        Work_Session). The flagged content is never treated as corrected.
        """
        source = source_actor if source_actor in ("supervisor", "verifier") else "supervisor"
        state = self.state_for(flag.flagged_content_ref)

        # R10.2: Run_Log first. A failure here must not let the flag be lost or
        # the content be deemed corrected (R10.6).
        try:
            self._run_log.record_hallucination_flag(
                session_id, flag, role_source=source, ts_ms=ts_ms
            )
        except RunLogWriteError:
            # R10.6: keep the flag unresolved and do NOT append a
            # Decision_Ledger event for a record the Run_Log could not hold. The
            # content stays un-corrected. The write-failure marker is built by
            # ``record_flag_safe`` for callers that prefer a value over a raise.
            state.resolved = False
            raise  # surfaced to the caller; the session is already paused.

        # R10.2: append the Decision_Ledger event only after the Run_Log entry
        # is durable.
        event = Event(
            event_id=uuid.uuid4().hex,
            project_id=self._project_id,
            task_id=task_id,
            event_type=EventType.HALLUCINATION_FLAGGED,
            payload_json=_flag_payload(flag, source_actor=source),
            created_at=flag.created_at,
            actor_type=source,  # type: ignore[arg-type]
            actor_id=source,
            constitution_version=self._constitution_version,
            correlation_id=correlation_id or f"hallucination:{flag.flagged_content_ref}",
            causation_id=causation_id,
        )
        persisted = self._events.append(event)

        return FlagRecordResult(
            flag=flag,
            recorded=True,
            run_log_entry_written=True,
            decision_event=persisted,
        )

    def record_flag_safe(
        self,
        flag: HallucinationFlag,
        *,
        session_id: str,
        source_actor: str = "supervisor",
        correlation_id: str | None = None,
        task_id: str | None = None,
        causation_id: str | None = None,
        ts_ms: str | None = None,
    ) -> FlagRecordResult:
        """Like :meth:`record_flag` but returns the R10.6 outcome instead of raising.

        Useful for callers that want to inspect the write-failure marker flag
        directly. On a Run_Log write failure this returns a
        :class:`FlagRecordResult` with ``recorded=False`` and a populated
        ``write_failure_flag``; the content is kept unresolved and no
        Decision_Ledger event is appended (R10.6).
        """
        try:
            return self.record_flag(
                flag,
                session_id=session_id,
                source_actor=source_actor,
                correlation_id=correlation_id,
                task_id=task_id,
                causation_id=causation_id,
                ts_ms=ts_ms,
            )
        except RunLogWriteError:
            state = self.state_for(flag.flagged_content_ref)
            state.resolved = False
            failure_flag = HallucinationFlag(
                flag_id=f"{flag.flag_id}-writefail",
                flagged_content_ref=flag.flagged_content_ref,
                violated_constraint_or_source=(
                    "Run_Log write failed while recording Hallucination_Flag "
                    f"{flag.flag_id!r}; flag kept unresolved, content NOT treated "
                    "as corrected (R10.6)"
                ),
                created_at=_now(),
            )
            return FlagRecordResult(
                flag=flag,
                recorded=False,
                run_log_entry_written=False,
                decision_event=None,
                write_failure_flag=failure_flag,
            )

    # -- R10.3: corrective directives ---------------------------------------
    def build_correction_instructions(self) -> list[str]:
        """Build a corrective instruction for every unresolved flag (R10.3).

        The Orchestrator folds these into the next Directive so the Executor
        corrects each currently-flagged content. Escalated (needs-human) content
        is excluded - it is no longer in the automated correction loop.
        """
        return [
            f"Correct flagged content {ref!r}: it has an unresolved "
            "Hallucination_Flag and must be revised before proceeding (R10.3)."
            for ref in self.unresolved_flags()
        ]

    # -- R10.5: correction responses, reflags, escalation -------------------
    def register_correction(self, content_ref: str) -> FlagState:
        """Record that the Executor responded to a correction for ``content_ref``.

        Increments the responded-correction count and resets the reflag marker
        (the content is now considered corrected pending the next assessment).
        Counts only Executor-responded corrections, per R10.5.
        """
        state = self.state_for(content_ref)
        state.responded_corrections += 1
        state.reflagged_after_corrections = False
        state.resolved = True
        return state

    def note_reflag(self, content_ref: str) -> FlagState:
        """Record that ``content_ref`` was flagged again after correction (R10.5).

        Marks the content as re-flagged and unresolved. Combined with the
        responded-correction count this drives :meth:`should_escalate`.
        """
        state = self.state_for(content_ref)
        state.resolved = False
        if state.responded_corrections > 0:
            state.reflagged_after_corrections = True
        return state

    def should_escalate(self, content_ref: str) -> bool:
        """Whether ``content_ref`` must be paused for human intervention (R10.5).

        ``True`` when the same content is still flagged after at least
        :data:`PERSISTENT_FLAG_CORRECTION_LIMIT` corrections the Executor has
        already responded to.
        """
        state = self._states.get(content_ref)
        if state is None or state.escalated:
            return False
        return (
            state.reflagged_after_corrections
            and state.responded_corrections >= PERSISTENT_FLAG_CORRECTION_LIMIT
        )

    def escalate_persistent_flag(
        self,
        content_ref: str,
        *,
        session_id: str,
        task_id: str | None = None,
        correlation_id: str | None = None,
        causation_id: str | None = None,
        ts_ms: str | None = None,
    ) -> Event:
        """Pause the session + mark content needs-human for a persistent flag (R10.5).

        Records the persistent-flag event to the Run_Log (a fault event noting the
        content is marked for human intervention) and appends a
        ``HUMAN_ESCALATED`` event (Decision_Ledger) recording the pause. Pausing
        the Work_Session itself is performed by the Run_Log write path / the
        Orchestrator; this method records the decision and marks the in-memory
        state escalated so the content leaves the automated correction loop.

        Raises
        ------
        ValueError
            If ``content_ref`` has not actually reached the escalation condition
            (guards against escalating prematurely).
        """
        if not self.should_escalate(content_ref):
            raise ValueError(
                f"content {content_ref!r} has not reached the persistent-flag "
                f"escalation condition ({PERSISTENT_FLAG_CORRECTION_LIMIT} "
                "responded corrections then re-flagged) (R10.5)"
            )
        state = self.state_for(content_ref)

        # R10.5: record the persistent-flag escalation to the Run_Log.
        detail = (
            f"persistent Hallucination_Flag on {content_ref!r}: still flagged "
            f"after {state.responded_corrections} responded corrections; "
            "Work_Session paused and content marked for human intervention (R10.5)"
        )
        self._run_log.record_fault_event(
            session_id, detail, role_source=_CONTROL_PLANE, ts_ms=ts_ms
        )

        event = Event(
            event_id=uuid.uuid4().hex,
            project_id=self._project_id,
            task_id=task_id,
            event_type=EventType.HUMAN_ESCALATED,
            payload_json={
                "reason": "persistent_hallucination_flag",
                "flagged_content_ref": content_ref,
                "responded_corrections": state.responded_corrections,
                "marked_needs_human": True,
            },
            created_at=_now(),
            actor_type="control_plane",
            actor_id="hallucination_tracker",
            constitution_version=self._constitution_version,
            correlation_id=correlation_id or f"hallucination:{content_ref}",
            causation_id=causation_id,
        )
        persisted = self._events.append(event)
        state.escalated = True
        state.resolved = False
        return persisted
