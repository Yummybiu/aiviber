"""Run_Log millisecond time-series + state-change recording and retrieval.

Spec tasks 20.1 / 20.2 (运行可观测性, Requirement 22 + R5.4 / R5.10).

This module is the load-bearing write/read surface for the ``run_log`` table
created in :mod:`dual_ai_orchestrator.persistence.schema`. It **reuses** the
shared SQLite connection and never issues DDL.

Guarantees (Requirement 22 / design.md 异常处理表 "Run_Log 写入失败"):

* **R22.1 - time-ordered, millisecond timestamps.** Every entry carries a
  ``ts_ms`` ISO-8601 timestamp at millisecond precision and the table's
  autoincrement ``seq`` preserves insertion (time) order for retrieval.
* **R22.2 - record role source / content / ms timestamp.** When a Cycle
  produces a Decision_Request, Supervisor_Decision, Hallucination_Flag or a
  fault event, the corresponding ``record_*`` helper persists its
  ``role_source``, serialized ``content`` and millisecond ``ts_ms`` (also
  underpins R5.4: a completed Cycle's Decision_Request + Supervisor_Decision are
  written to the Run_Log).
* **R22.3 - live progress info.** :meth:`RunLog.update_progress` /
  :meth:`RunLog.get_progress` maintain a per-session snapshot of the current
  Cycle sequence, active role, Task_State and current budget consumption.
  Updates are applied synchronously, so the snapshot reflects a field change
  well within the required one second.
* **R22.4 - state-change records.** :meth:`RunLog.record_state_change` records
  the previous state, the new state and a millisecond change timestamp whenever
  a Work_Session status or any Task_State changes.
* **R22.5 - filtered retrieval.** :meth:`RunLog.query` returns exactly the
  entries matching any combination of ``session_id`` / ``role_source`` /
  ``entry_type`` / time range, in time order.
* **R22.6 / R5.10 - write-failure handling.** If a Run_Log write fails, the
  already-written entries are retained, the owning Work_Session is paused, and a
  :class:`RunLogWriteError` is raised so the caller does not treat the entry as
  recorded.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict

# Reuse the canonical Run_Log row value object defined alongside the atomic
# checkpoint writer so both write paths agree on the row shape (R22.1).
from dual_ai_orchestrator.persistence.checkpoint_store import RunLogEntry

# ---------------------------------------------------------------------------
# Entry-type constants (R22.2 / R22.4). Stored verbatim in ``run_log.entry_type``
# and used as the retrieval filter for R22.5.
# ---------------------------------------------------------------------------
ENTRY_CYCLE = "CYCLE"
ENTRY_DECISION_REQUEST = "DECISION_REQUEST"
ENTRY_SUPERVISOR_DECISION = "SUPERVISOR_DECISION"
ENTRY_HALLUCINATION_FLAG = "HALLUCINATION_FLAG"
ENTRY_FAULT_EVENT = "FAULT_EVENT"
ENTRY_STATE_CHANGE = "STATE_CHANGE"

#: Work_Session status used when a Run_Log write failure forces a pause
#: (R22.6 / R5.10). Matches ``WorkSession.status`` Literal.
_PAUSED_STATUS = "PAUSED"

_INSERT_SQL = """
INSERT INTO run_log
    (session_id, role_source, entry_type, content, prev_state, new_state, ts_ms)
VALUES (?, ?, ?, ?, ?, ?, ?)
"""


def _dt_to_text(dt: datetime) -> str:
    """Serialize a datetime to ISO-8601 text with millisecond precision."""
    return dt.isoformat(timespec="milliseconds")


def _now_text() -> str:
    return _dt_to_text(datetime.now(timezone.utc))


def _to_ts_text(value: datetime | str | None) -> str | None:
    """Normalize a time bound to ISO-8601 millisecond text for comparison."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return _dt_to_text(value)
    return value


class RunLogWriteError(RuntimeError):
    """Raised when a Run_Log write fails (R22.6 / R5.10).

    Signals that the entry was *not* recorded. Entries written before the
    failure are retained, and the owning Work_Session has been paused (see
    :attr:`paused`). The caller must not treat the failed entry as recorded.
    """

    def __init__(self, message: str, *, session_id: str, paused: bool) -> None:
        super().__init__(message)
        self.session_id = session_id
        #: Whether the owning Work_Session was successfully paused.
        self.paused = paused


class ProgressInfo(BaseModel):
    """Live run progress snapshot for a Work_Session (R22.3).

    Holds the current Cycle sequence number, active role, Task_State and current
    budget consumption, plus the millisecond timestamp of the last update.
    """

    model_config = ConfigDict(frozen=True)

    session_id: str
    cycle_seq: int | None = None
    active_role: str | None = None
    task_state: str | None = None
    budget_consumed: float | None = None
    updated_at: str  # millisecond ISO-8601 timestamp of the last update


class RunLog:
    """Run_Log writer / reader over an open connection (Req 22).

    The caller owns the :class:`sqlite3.Connection` lifecycle; this store never
    opens, closes or migrates it. Each successful write commits immediately so
    already-recorded entries are durable and retained even if a subsequent write
    fails (R22.6).
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        # In-memory live progress snapshots keyed by session_id (R22.3). Updated
        # synchronously, so a read always reflects the latest field change.
        self._progress: dict[str, ProgressInfo] = {}

    # -- generic write (R22.1 / R22.2) --------------------------------------
    def record(
        self,
        session_id: str,
        *,
        entry_type: str,
        role_source: str | None = None,
        content: str | None = None,
        prev_state: str | None = None,
        new_state: str | None = None,
        ts_ms: str | None = None,
    ) -> RunLogEntry:
        """Append one Run_Log entry and return it (R22.1).

        ``ts_ms`` defaults to the current time at millisecond precision. On a
        write failure the already-written entries are retained, the Work_Session
        is paused and :class:`RunLogWriteError` is raised (R22.6 / R5.10).
        """
        if not session_id:
            raise ValueError("session_id must be a non-empty string")
        stamp = ts_ms or _now_text()
        entry = RunLogEntry(
            role_source=role_source,
            entry_type=entry_type,
            content=content,
            prev_state=prev_state,
            new_state=new_state,
            ts_ms=stamp,
        )
        self._insert(session_id, entry)
        return entry

    # -- R22.2 cycle-event convenience helpers ------------------------------
    def record_cycle(
        self,
        session_id: str,
        *,
        content: str | None = None,
        role_source: str = "control_plane",
        ts_ms: str | None = None,
    ) -> RunLogEntry:
        """Record a completed Cycle (R5.4 / R22.2)."""
        return self.record(
            session_id,
            entry_type=ENTRY_CYCLE,
            role_source=role_source,
            content=content,
            ts_ms=ts_ms,
        )

    def record_decision_request(
        self,
        session_id: str,
        decision_request: object,
        *,
        role_source: str = "executor",
        ts_ms: str | None = None,
    ) -> RunLogEntry:
        """Record a Decision_Request's role source + content (R22.2)."""
        return self.record(
            session_id,
            entry_type=ENTRY_DECISION_REQUEST,
            role_source=role_source,
            content=_serialize(decision_request),
            ts_ms=ts_ms,
        )

    def record_supervisor_decision(
        self,
        session_id: str,
        supervisor_decision: object,
        *,
        role_source: str = "supervisor",
        ts_ms: str | None = None,
    ) -> RunLogEntry:
        """Record a Supervisor_Decision's role source + content (R22.2)."""
        return self.record(
            session_id,
            entry_type=ENTRY_SUPERVISOR_DECISION,
            role_source=role_source,
            content=_serialize(supervisor_decision),
            ts_ms=ts_ms,
        )

    def record_hallucination_flag(
        self,
        session_id: str,
        flag: object,
        *,
        role_source: str = "supervisor",
        ts_ms: str | None = None,
    ) -> RunLogEntry:
        """Record a Hallucination_Flag's role source + content (R22.2)."""
        return self.record(
            session_id,
            entry_type=ENTRY_HALLUCINATION_FLAG,
            role_source=role_source,
            content=_serialize(flag),
            ts_ms=ts_ms,
        )

    def record_fault_event(
        self,
        session_id: str,
        content: object,
        *,
        role_source: str = "control_plane",
        ts_ms: str | None = None,
    ) -> RunLogEntry:
        """Record a fault event's role source + content (R22.2)."""
        return self.record(
            session_id,
            entry_type=ENTRY_FAULT_EVENT,
            role_source=role_source,
            content=_serialize(content),
            ts_ms=ts_ms,
        )

    # -- R22.4 state-change record ------------------------------------------
    def record_state_change(
        self,
        session_id: str,
        *,
        prev_state: str | None,
        new_state: str,
        role_source: str = "control_plane",
        content: str | None = None,
        ts_ms: str | None = None,
    ) -> RunLogEntry:
        """Record a Work_Session / Task_State transition (R22.4).

        Persists the previous state, the new state and a millisecond change
        timestamp.
        """
        return self.record(
            session_id,
            entry_type=ENTRY_STATE_CHANGE,
            role_source=role_source,
            content=content,
            prev_state=prev_state,
            new_state=new_state,
            ts_ms=ts_ms,
        )

    # -- R22.3 live progress info -------------------------------------------
    def update_progress(
        self,
        session_id: str,
        *,
        cycle_seq: int | None = None,
        active_role: str | None = None,
        task_state: str | None = None,
        budget_consumed: float | None = None,
    ) -> ProgressInfo:
        """Update the live progress snapshot for ``session_id`` (R22.3).

        Only the supplied fields are changed; the rest carry over from the
        previous snapshot. The update is applied synchronously and stamps a
        fresh ``updated_at``, so a subsequent :meth:`get_progress` reflects the
        change immediately (well within the one-second requirement).
        """
        if not session_id:
            raise ValueError("session_id must be a non-empty string")
        existing = self._progress.get(session_id)
        snapshot = ProgressInfo(
            session_id=session_id,
            cycle_seq=cycle_seq if cycle_seq is not None
            else (existing.cycle_seq if existing else None),
            active_role=active_role if active_role is not None
            else (existing.active_role if existing else None),
            task_state=task_state if task_state is not None
            else (existing.task_state if existing else None),
            budget_consumed=budget_consumed if budget_consumed is not None
            else (existing.budget_consumed if existing else None),
            updated_at=_now_text(),
        )
        self._progress[session_id] = snapshot
        return snapshot

    def get_progress(self, session_id: str) -> ProgressInfo | None:
        """Return the current live progress snapshot, or ``None`` (R22.3)."""
        return self._progress.get(session_id)

    # -- R22.5 retrieval -----------------------------------------------------
    def query(
        self,
        *,
        session_id: str | None = None,
        role_source: str | None = None,
        entry_type: str | None = None,
        start_ms: datetime | str | None = None,
        end_ms: datetime | str | None = None,
    ) -> list[dict]:
        """Retrieve Run_Log entries by role source / type / time range (R22.5).

        Any filter left as ``None`` imposes no constraint; the time window is
        inclusive on both ends. Results are returned in time (insertion) order
        via the autoincrement ``seq``, and the returned set is exactly the
        entries matching the supplied condition (nothing more, nothing less).
        """
        sql = (
            "SELECT seq, session_id, role_source, entry_type, content, "
            "prev_state, new_state, ts_ms FROM run_log"
        )
        clauses: list[str] = []
        params: list[object] = []

        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if role_source is not None:
            clauses.append("role_source = ?")
            params.append(role_source)
        if entry_type is not None:
            clauses.append("entry_type = ?")
            params.append(entry_type)
        start_text = _to_ts_text(start_ms)
        if start_text is not None:
            clauses.append("ts_ms >= ?")
            params.append(start_text)
        end_text = _to_ts_text(end_ms)
        if end_text is not None:
            clauses.append("ts_ms <= ?")
            params.append(end_text)

        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY seq ASC"

        rows = self._conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    # -- internals -----------------------------------------------------------
    def _insert(self, session_id: str, entry: RunLogEntry) -> None:
        try:
            self._conn.execute(
                _INSERT_SQL,
                (
                    session_id,
                    entry.role_source,
                    entry.entry_type,
                    entry.content,
                    entry.prev_state,
                    entry.new_state,
                    entry.ts_ms,
                ),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            # R22.6 / R5.10: retain already-written entries (they were committed
            # by prior calls), pause the Work_Session, and surface a write error.
            self._conn.rollback()
            paused = self._pause_session(session_id)
            raise RunLogWriteError(
                f"failed to write run_log entry for session {session_id!r}: {exc}",
                session_id=session_id,
                paused=paused,
            ) from exc

    def _pause_session(self, session_id: str) -> bool:
        """Pause the Work_Session after a Run_Log write failure (R22.6/R5.10).

        Best-effort: returns ``True`` if the session row was set to ``PAUSED``.
        If even this write fails, returns ``False`` so the raised error reports
        that the pause could not be persisted.
        """
        try:
            cur = self._conn.execute(
                "UPDATE work_sessions SET status = ? WHERE session_id = ?",
                (_PAUSED_STATUS, session_id),
            )
            self._conn.commit()
            return cur.rowcount > 0
        except sqlite3.Error:
            self._conn.rollback()
            return False


def _serialize(content: object) -> str | None:
    """Serialize Run_Log content to text (R22.2).

    Pydantic models are dumped to JSON; ``None`` passes through; everything else
    is stringified. Keeps the ``run_log.content`` TEXT column self-describing.
    """
    if content is None:
        return None
    if isinstance(content, str):
        return content
    model_dump_json = getattr(content, "model_dump_json", None)
    if callable(model_dump_json):
        return model_dump_json()
    return str(content)


__all__ = [
    "RunLog",
    "RunLogEntry",
    "RunLogWriteError",
    "ProgressInfo",
    "ENTRY_CYCLE",
    "ENTRY_DECISION_REQUEST",
    "ENTRY_SUPERVISOR_DECISION",
    "ENTRY_HALLUCINATION_FLAG",
    "ENTRY_FAULT_EVENT",
    "ENTRY_STATE_CHANGE",
]
