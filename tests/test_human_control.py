"""Unit tests for human-in-the-loop intervention & control (spec task 22.1).

Covers Requirement 21 against a real on-disk SQLite database:

* R21.1 - a stop request against a RUNNING session pauses it (status PAUSED)
  and returns a paused notification; the cooperative stop marker is exposed for
  the Orchestrator loop.
* R21.2 - a stop request against a non-running session is rejected and the
  status is left unchanged.
* R21.3 - while paused the user may view the Run_Log, the four Ledger
  projections and the current Artifact; these are blocked outside PAUSED.
* R21.4 - while paused the user may edit the Artifact (new version) and add a
  human Directive (1-10000 chars) appended to the unified event stream.
* R21.5 - an empty / over-length Directive is rejected and the Project context
  is left unchanged (no event appended).
* R21.6 / R24.6 - a resume request against a paused session continues from the
  latest complete checkpoint's NEXT Cycle (no completed Cycle repeated).
* R21.7 - a resume request against a non-paused session is rejected and the
  status is left unchanged.
* R21.8 - reaching a confirmation-enabled Intervention_Point pauses the session
  and waits for the user's confirmation before continuing.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import (
    EventType,
    WorkSession,
)
from dual_ai_orchestrator.control_plane import (
    DIRECTIVE_MAX_LEN,
    DIRECTIVE_MIN_LEN,
    ControlErrorCode,
    HumanControl,
    HumanControlError,
    SessionNotFoundError,
)
from dual_ai_orchestrator.persistence import init_db
from dual_ai_orchestrator.persistence.artifact_repository import ArtifactRepository
from dual_ai_orchestrator.persistence.checkpoint_store import CheckpointStore
from dual_ai_orchestrator.persistence.ledger_projection import LedgerType

_NOW = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


def _seed_session(
    conn: sqlite3.Connection,
    *,
    session_id: str = "sess-1",
    project_id: str = "proj-1",
    status: str = "RUNNING",
    completed_cycles: int = 0,
    iteration_limit: int = 20,
) -> WorkSession:
    conn.execute(
        """
        INSERT INTO work_sessions
            (session_id, project_id, status, completed_cycles, iteration_limit, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            project_id,
            status,
            completed_cycles,
            iteration_limit,
            _NOW.isoformat(timespec="milliseconds"),
        ),
    )
    conn.commit()
    return WorkSession(
        session_id=session_id,
        project_id=project_id,
        status=status,
        completed_cycles=completed_cycles,
        iteration_limit=iteration_limit,
    )


@pytest.fixture
def hc(db: sqlite3.Connection) -> HumanControl:
    return HumanControl(db)


# --- R21.1 / R21.2: stop ----------------------------------------------------
def test_stop_running_pauses(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    result = hc.stop("sess-1")
    assert result.ok is True
    assert result.status == "PAUSED"
    assert result.error_code is None
    assert hc.get_session("sess-1").status == "PAUSED"


def test_stop_records_state_change_in_run_log(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    hc.stop("sess-1")
    rows = hc._run_log.query(session_id="sess-1", entry_type="STATE_CHANGE")
    assert any(r["prev_state"] == "RUNNING" and r["new_state"] == "PAUSED" for r in rows)


@pytest.mark.parametrize("status", ["PAUSED", "NEEDS_HUMAN", "COMPLETED"])
def test_stop_non_running_rejected(db: sqlite3.Connection, hc: HumanControl, status: str) -> None:
    _seed_session(db, status=status)
    result = hc.stop("sess-1")
    assert result.ok is False
    assert result.error_code is ControlErrorCode.NOT_RUNNING
    # R21.2: status unchanged.
    assert result.status == status
    assert hc.get_session("sess-1").status == status


def test_stop_unknown_session_raises(hc: HumanControl) -> None:
    with pytest.raises(SessionNotFoundError):
        hc.stop("missing")


def test_cooperative_stop_marker(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    assert hc.request_stop("sess-1") is True
    assert hc.is_stop_requested("sess-1") is True
    # Applying the stop clears the marker.
    hc.stop("sess-1")
    assert hc.is_stop_requested("sess-1") is False


def test_request_stop_on_non_running_returns_false(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="PAUSED")
    assert hc.request_stop("sess-1") is False
    assert hc.is_stop_requested("sess-1") is False


# --- R21.6 / R21.7 / R24.6: resume -----------------------------------------
def test_resume_paused_without_checkpoint(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="PAUSED", completed_cycles=3)
    result = hc.resume("sess-1")
    assert result.ok is True
    assert result.status == "RUNNING"
    # No checkpoint -> pause point is completed_cycles, continue at next.
    assert result.resume_from_cycle == 3
    assert result.next_cycle == 4
    assert hc.get_session("sess-1").status == "RUNNING"


def test_resume_continues_from_checkpoint_next_cycle(db: sqlite3.Connection, hc: HumanControl) -> None:
    session = _seed_session(db, status="PAUSED", completed_cycles=5)
    # Persist a complete checkpoint at cycle 5 (R24.6 resume point).
    CheckpointStore(db).commit_cycle(
        session=session.model_copy(update={"status": "PAUSED"}),
        cycle_seq=5,
    )
    result = hc.resume("sess-1")
    assert result.ok is True
    # R24.6: continue from the NEXT cycle after the last persisted one.
    assert result.resume_from_cycle == 5
    assert result.next_cycle == 6


@pytest.mark.parametrize("status", ["RUNNING", "NEEDS_HUMAN", "COMPLETED"])
def test_resume_non_paused_rejected(db: sqlite3.Connection, hc: HumanControl, status: str) -> None:
    _seed_session(db, status=status)
    result = hc.resume("sess-1")
    assert result.ok is False
    assert result.error_code is ControlErrorCode.NOT_PAUSED
    # R21.7: status unchanged.
    assert hc.get_session("sess-1").status == status


# --- R21.3: paused-state observation ---------------------------------------
def test_view_run_log_requires_paused(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    with pytest.raises(HumanControlError):
        hc.view_run_log("sess-1")


def test_view_run_log_while_paused(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="PAUSED")
    hc._run_log.record_cycle("sess-1", content="cycle 1 done")
    rows = hc.view_run_log("sess-1")
    assert any(r["entry_type"] == "CYCLE" for r in rows)


def test_view_ledgers_while_paused(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="PAUSED")
    ledgers = hc.view_ledgers("sess-1")
    assert set(ledgers.keys()) == set(LedgerType)
    for entries in ledgers.values():
        assert entries == []


def test_view_current_artifact_while_paused(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="PAUSED")
    ArtifactRepository(db).save("art-1", "v1 content", cycle_seq=1)
    ArtifactRepository(db).save("art-1", "v2 content", cycle_seq=2)
    art = hc.view_current_artifact("sess-1", "art-1")
    assert art is not None
    assert art.version == 2
    assert art.content == "v2 content"


def test_view_blocked_when_not_paused(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    with pytest.raises(HumanControlError):
        hc.view_ledgers("sess-1")
    with pytest.raises(HumanControlError):
        hc.view_current_artifact("sess-1", "art-1")


# --- R21.4: edit Artifact ---------------------------------------------------
def test_edit_artifact_while_paused_creates_new_version(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="PAUSED")
    ArtifactRepository(db).save("art-1", "original", cycle_seq=1)
    result = hc.edit_artifact("sess-1", "art-1", "edited by human", cycle_seq=2)
    assert result.ok is True
    assert result.artifact.version == 2
    assert result.artifact.content == "edited by human"


def test_edit_artifact_requires_paused(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    with pytest.raises(HumanControlError):
        hc.edit_artifact("sess-1", "art-1", "x")


# --- R21.4 / R21.5: add human Directive ------------------------------------
def test_add_directive_valid(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="PAUSED")
    result = hc.add_human_directive("sess-1", "Focus on the memory-failure hypothesis")
    assert result.ok is True
    assert result.directive_id is not None
    directives = hc.list_human_directives("proj-1")
    assert len(directives) == 1
    assert directives[0]["text"] == "Focus on the memory-failure hypothesis"


def test_add_directive_appends_event(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="PAUSED")
    hc.add_human_directive("sess-1", "do X")
    events = hc._events.query(
        event_type=EventType.HUMAN_DIRECTIVE_ADDED, project_id="proj-1"
    )
    assert len(events) == 1
    assert events[0].actor_type == "human"


@pytest.mark.parametrize("length", [DIRECTIVE_MIN_LEN, 500, DIRECTIVE_MAX_LEN])
def test_add_directive_boundary_lengths_accepted(
    db: sqlite3.Connection, hc: HumanControl, length: int
) -> None:
    _seed_session(db, status="PAUSED")
    result = hc.add_human_directive("sess-1", "a" * length)
    assert result.ok is True


@pytest.mark.parametrize("text", ["", "a" * (DIRECTIVE_MAX_LEN + 1)])
def test_add_directive_invalid_rejected_context_unchanged(
    db: sqlite3.Connection, hc: HumanControl, text: str
) -> None:
    _seed_session(db, status="PAUSED")
    result = hc.add_human_directive("sess-1", text)
    assert result.ok is False
    assert result.error_code is ControlErrorCode.INVALID_DIRECTIVE
    # R21.5: Project context unchanged - no event appended.
    assert hc.list_human_directives("proj-1") == []


def test_add_directive_requires_paused(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    with pytest.raises(HumanControlError):
        hc.add_human_directive("sess-1", "do X")


# --- R21.8: Intervention_Point confirmation --------------------------------
def test_reach_point_without_confirmation_continues(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    result = hc.reach_intervention_point("sess-1", "plan_approval")
    assert result.paused is False
    assert result.awaiting_confirmation is False
    assert hc.get_session("sess-1").status == "RUNNING"


def test_reach_confirmation_point_pauses_and_waits(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    hc.enable_confirmation("plan_approval")
    result = hc.reach_intervention_point("sess-1", "plan_approval")
    assert result.paused is True
    assert result.awaiting_confirmation is True
    assert result.status == "PAUSED"
    assert hc.get_session("sess-1").status == "PAUSED"
    assert hc.is_awaiting_confirmation("sess-1") is True
    assert hc.pending_confirmation_point("sess-1") == "plan_approval"


def test_confirm_resumes_session(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    hc.enable_confirmation("plan_approval")
    hc.reach_intervention_point("sess-1", "plan_approval")
    confirmation = hc.confirm_intervention_point("sess-1", "plan_approval")
    assert confirmation.ok is True
    assert confirmation.status == "RUNNING"
    assert hc.is_awaiting_confirmation("sess-1") is False
    assert hc.get_session("sess-1").status == "RUNNING"


def test_confirm_without_pending_rejected(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    result = hc.confirm_intervention_point("sess-1", "plan_approval")
    assert result.ok is False
    assert result.error_code is ControlErrorCode.NOT_PAUSED


def test_confirm_wrong_point_rejected(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    hc.enable_confirmation("plan_approval")
    hc.reach_intervention_point("sess-1", "plan_approval")
    result = hc.confirm_intervention_point("sess-1", "other_point")
    assert result.ok is False
    # The pending confirmation is preserved.
    assert hc.pending_confirmation_point("sess-1") == "plan_approval"


def test_disable_confirmation(db: sqlite3.Connection, hc: HumanControl) -> None:
    _seed_session(db, status="RUNNING")
    hc.enable_confirmation("plan_approval")
    hc.disable_confirmation("plan_approval")
    result = hc.reach_intervention_point("sess-1", "plan_approval")
    assert result.paused is False


def test_initial_confirm_points_constructor(db: sqlite3.Connection) -> None:
    _seed_session(db, status="RUNNING")
    hc = HumanControl(db, confirm_required_points={"plan_approval"})
    assert hc.requires_confirmation("plan_approval") is True
    result = hc.reach_intervention_point("sess-1", "plan_approval")
    assert result.paused is True
