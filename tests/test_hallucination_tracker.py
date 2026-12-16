"""Unit tests for the Hallucination_Flag lifecycle tracker.

Spec task 17.5 (Req 10.2 / 10.3 / 10.5 / 10.6). Covers:

* R10.2 - a flag is recorded to the Run_Log AND the Decision_Ledger, carrying the
  flagged content reference, source identity and generation time;
* R10.3 - unresolved flags surface corrective instructions for the next Directive;
* R10.5 - the same content still flagged after 3 responded corrections pauses the
  session, marks the content needs-human and records to the Run_Log;
* R10.6 - a Run_Log write failure keeps the flag unresolved, produces a
  write-failure marker, appends NO Decision_Ledger event and never treats the
  content as corrected.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.cognitive_plane.hallucination_tracker import (
    PERSISTENT_FLAG_CORRECTION_LIMIT,
    HallucinationTracker,
)
from dual_ai_orchestrator.common.models import EventType, HallucinationFlag
from dual_ai_orchestrator.persistence import (
    CheckpointStore,
    EventStore,
    LedgerProjection,
    LedgerType,
    RunLog,
    RunLogWriteError,
    init_db,
)
from dual_ai_orchestrator.common.models import WorkSession

NOW = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def tracker(db: sqlite3.Connection) -> HallucinationTracker:
    return HallucinationTracker(
        event_store=EventStore(db),
        run_log=RunLog(db),
        project_id="p1",
        constitution_version=2,
    )


def _seed_session(db: sqlite3.Connection, session_id: str = "s1") -> None:
    CheckpointStore(db).commit_cycle(
        session=WorkSession(
            session_id=session_id,
            project_id="p1",
            status="RUNNING",
            completed_cycles=0,
            iteration_limit=20,
        ),
        cycle_seq=0,
    )


def _flag(flag_id: str = "f1", content_ref: str = "claim-3") -> HallucinationFlag:
    return HallucinationFlag(
        flag_id=flag_id,
        flagged_content_ref=content_ref,
        violated_constraint_or_source="fabricated citation",
        created_at=NOW,
    )


# ---------------------------------------------------------------------------
# R10.2 record to Run_Log + Decision_Ledger
# ---------------------------------------------------------------------------


def test_record_flag_writes_run_log_and_decision_ledger(
    db: sqlite3.Connection, tracker: HallucinationTracker
) -> None:
    result = tracker.record_flag(_flag(), session_id="s1", source_actor="verifier")

    assert result.recorded is True
    assert result.run_log_entry_written is True

    # Run_Log entry recorded with role source + content (R10.2).
    rows = RunLog(db).query(session_id="s1", entry_type="HALLUCINATION_FLAG")
    assert len(rows) == 1
    assert rows[0]["role_source"] == "verifier"
    assert "claim-3" in rows[0]["content"]

    # Decision_Ledger projection contains the HALLUCINATION_FLAGGED event (R10.2).
    entries = LedgerProjection(db).project(LedgerType.DECISION)
    flagged = [e for e in entries if e.event_type == EventType.HALLUCINATION_FLAGGED]
    assert len(flagged) == 1
    payload = flagged[0].payload
    assert payload["flagged_content_ref"] == "claim-3"
    assert payload["violated_constraint_or_source"] == "fabricated citation"
    assert payload["source_actor"] == "verifier"
    assert payload["created_at"].startswith("2024-01-01T12:00:00")


def test_record_flag_opens_unresolved_state(tracker: HallucinationTracker) -> None:
    tracker.record_flag(_flag(), session_id="s1")
    assert tracker.unresolved_flags() == ["claim-3"]


# ---------------------------------------------------------------------------
# R10.3 corrective directives for unresolved flags
# ---------------------------------------------------------------------------


def test_build_correction_instructions_for_unresolved(
    tracker: HallucinationTracker,
) -> None:
    tracker.record_flag(_flag("f1", "claim-3"), session_id="s1")
    tracker.record_flag(_flag("f2", "claim-7"), session_id="s1")

    instructions = tracker.build_correction_instructions()
    assert len(instructions) == 2
    joined = " ".join(instructions)
    assert "claim-3" in joined
    assert "claim-7" in joined


def test_resolved_flag_drops_out_of_directives(tracker: HallucinationTracker) -> None:
    tracker.record_flag(_flag(content_ref="claim-3"), session_id="s1")
    tracker.register_correction("claim-3")
    assert tracker.build_correction_instructions() == []
    assert tracker.unresolved_flags() == []


# ---------------------------------------------------------------------------
# R10.5 escalate after 3 responded corrections then re-flag
# ---------------------------------------------------------------------------


def test_escalation_after_three_responded_corrections(
    db: sqlite3.Connection, tracker: HallucinationTracker
) -> None:
    _seed_session(db, "s1")
    ref = "claim-3"
    tracker.record_flag(_flag(content_ref=ref), session_id="s1")

    # Three correction directives, each responded to by the Executor, each
    # followed by a re-flag of the same content.
    for _ in range(PERSISTENT_FLAG_CORRECTION_LIMIT):
        tracker.register_correction(ref)
        tracker.note_reflag(ref)

    assert tracker.should_escalate(ref) is True
    event = tracker.escalate_persistent_flag(ref, session_id="s1")

    # R10.5: HUMAN_ESCALATED recorded (Decision_Ledger) marking needs-human.
    assert event.event_type == EventType.HUMAN_ESCALATED
    assert event.payload_json["marked_needs_human"] is True
    assert event.payload_json["flagged_content_ref"] == ref

    # R10.5: persistent-flag event recorded to the Run_Log as a fault event.
    rows = RunLog(db).query(session_id="s1", entry_type="FAULT_EVENT")
    assert any("persistent" in (r["content"] or "") for r in rows)

    # escalated content leaves the automated correction loop (R10.3).
    assert ref not in tracker.unresolved_flags()


def test_no_escalation_before_three_corrections(tracker: HallucinationTracker) -> None:
    ref = "claim-3"
    tracker.record_flag(_flag(content_ref=ref), session_id="s1")
    for _ in range(PERSISTENT_FLAG_CORRECTION_LIMIT - 1):
        tracker.register_correction(ref)
        tracker.note_reflag(ref)
    assert tracker.should_escalate(ref) is False
    with pytest.raises(ValueError):
        tracker.escalate_persistent_flag(ref, session_id="s1")


def test_corrections_without_reflag_do_not_escalate(
    tracker: HallucinationTracker,
) -> None:
    ref = "claim-3"
    tracker.record_flag(_flag(content_ref=ref), session_id="s1")
    # Responded corrections but the content is never flagged again -> resolved.
    for _ in range(PERSISTENT_FLAG_CORRECTION_LIMIT + 2):
        tracker.register_correction(ref)
    assert tracker.should_escalate(ref) is False


# ---------------------------------------------------------------------------
# R10.6 Run_Log write failure handling
# ---------------------------------------------------------------------------


def _install_run_log_failure_trigger(db: sqlite3.Connection) -> None:
    db.execute(
        "CREATE TRIGGER trg_fail_run_log BEFORE INSERT ON run_log "
        "BEGIN SELECT RAISE(ABORT, 'injected run_log failure'); END;"
    )
    db.commit()


def test_run_log_write_failure_keeps_flag_unresolved_no_event(
    db: sqlite3.Connection, tracker: HallucinationTracker
) -> None:
    _seed_session(db, "s1")
    _install_run_log_failure_trigger(db)

    with pytest.raises(RunLogWriteError):
        tracker.record_flag(_flag(content_ref="claim-3"), session_id="s1")

    # R10.6: flag kept unresolved, content NOT treated as corrected.
    state = tracker.state_for("claim-3")
    assert state.resolved is False
    assert "claim-3" in tracker.unresolved_flags()

    # R10.6: NO HALLUCINATION_FLAGGED event appended (Run_Log could not hold it).
    db.execute("DROP TRIGGER trg_fail_run_log")
    db.commit()
    entries = LedgerProjection(db).project(LedgerType.DECISION)
    assert [e for e in entries if e.event_type == EventType.HALLUCINATION_FLAGGED] == []


def test_record_flag_safe_returns_write_failure_marker(
    db: sqlite3.Connection, tracker: HallucinationTracker
) -> None:
    _seed_session(db, "s1")
    _install_run_log_failure_trigger(db)

    result = tracker.record_flag_safe(_flag(content_ref="claim-3"), session_id="s1")

    assert result.recorded is False
    assert result.run_log_entry_written is False
    assert result.decision_event is None
    # R10.6: distinct write-failure marker flag produced.
    assert result.write_failure_flag is not None
    assert "R10.6" in result.write_failure_flag.violated_constraint_or_source
    assert result.write_failure_flag.resolved is False
    # content stays unresolved
    assert "claim-3" in tracker.unresolved_flags()
