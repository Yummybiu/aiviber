"""Unit tests for the Run_Log writer/reader (spec tasks 20.1 / 20.2).

Covers, against a real on-disk SQLite database:

* R22.1 - entries carry millisecond ``ts_ms`` and retrieve in time order;
* R22.2 - Decision_Request / Supervisor_Decision / Hallucination_Flag / fault
  events record role source + content + ms timestamp (also R5.4);
* R22.3 - live progress snapshot (cycle seq / active role / Task_State / budget)
  updates synchronously and merges partial updates;
* R22.4 - state-change entries record prev/new state + ms timestamp;
* R22.5 - retrieval filters by role source / entry type / time range exactly;
* R22.6 / R5.10 - a write failure retains prior entries, pauses the
  Work_Session and raises :class:`RunLogWriteError`.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.common.models import (
    DecisionRequest,
    Option,
    SupervisorDecision,
    Triage,
    WorkSession,
)
from dual_ai_orchestrator.persistence import (
    ENTRY_DECISION_REQUEST,
    ENTRY_FAULT_EVENT,
    ENTRY_HALLUCINATION_FLAG,
    ENTRY_STATE_CHANGE,
    ENTRY_SUPERVISOR_DECISION,
    CheckpointStore,
    RunLog,
    RunLogWriteError,
    init_db,
)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def run_log(db: sqlite3.Connection) -> RunLog:
    return RunLog(db)


def _seed_session(db: sqlite3.Connection, session_id: str = "s1") -> WorkSession:
    """Persist a RUNNING Work_Session via the checkpoint store for pause tests."""
    session = WorkSession(
        session_id=session_id,
        project_id="p1",
        status="RUNNING",
        completed_cycles=0,
        iteration_limit=20,
    )
    CheckpointStore(db).commit_cycle(session=session, cycle_seq=0)
    return session


def _make_decision_request() -> DecisionRequest:
    return DecisionRequest(
        current_objective="diagnose memory failure",
        completed="read project brief",
        decision_to_make="pick baseline",
        options=[Option(option_id="A", description="baseline x")],
        evidence_per_option={"A": "prior work"},
        cost_and_duration="1h",
        reversibility="reversible",
        main_uncertainty="data quality",
        recommended_choice="A",
        if_postponed="blocks progress",
    )


def _make_supervisor_decision() -> SupervisorDecision:
    return SupervisorDecision(
        decision="approve A",
        why="evidence sufficient",
        missing_evidence="none",
        required_validation="verifier review",
        allowed_actions=["proceed"],
        forbidden_shortcuts=["skip review"],
        confidence=0.8,
        escalate_to_human=False,
        triage=Triage.AUTO_DECIDE,
    )


# --- R22.1 millisecond timestamps + time ordering ---------------------------
def test_entries_carry_millisecond_timestamp_and_time_order(run_log: RunLog) -> None:
    run_log.record(
        "s1", entry_type="CYCLE", role_source="control_plane", ts_ms="2024-01-01T00:00:00.001+00:00"
    )
    run_log.record(
        "s1", entry_type="CYCLE", role_source="control_plane", ts_ms="2024-01-01T00:00:00.002+00:00"
    )

    rows = run_log.query(session_id="s1")
    assert [r["ts_ms"] for r in rows] == [
        "2024-01-01T00:00:00.001+00:00",
        "2024-01-01T00:00:00.002+00:00",
    ]
    # millisecond precision retained in the stored text
    assert rows[0]["ts_ms"].endswith(".001+00:00")
    # autoincrement seq preserves insertion (time) order
    assert rows[0]["seq"] < rows[1]["seq"]


def test_default_timestamp_is_millisecond_precision(run_log: RunLog) -> None:
    entry = run_log.record("s1", entry_type="CYCLE")
    # ISO-8601 ms text has exactly 3 fractional digits.
    frac = entry.ts_ms.split(".")[1]
    assert len(frac.split("+")[0].split("-")[0]) == 3


# --- R22.2 / R5.4 record role source + content ------------------------------
def test_record_decision_request_captures_role_and_content(run_log: RunLog) -> None:
    dr = _make_decision_request()
    run_log.record_decision_request("s1", dr, role_source="executor")

    rows = run_log.query(session_id="s1", entry_type=ENTRY_DECISION_REQUEST)
    assert len(rows) == 1
    assert rows[0]["role_source"] == "executor"
    assert "diagnose memory failure" in rows[0]["content"]
    assert rows[0]["ts_ms"]


def test_record_supervisor_decision_and_flag_and_fault(run_log: RunLog) -> None:
    run_log.record_supervisor_decision("s1", _make_supervisor_decision())
    run_log.record_hallucination_flag("s1", {"flag_id": "f1", "ref": "claim-3"})
    run_log.record_fault_event("s1", "api_timeout after 120s")

    by_type = {r["entry_type"]: r for r in run_log.query(session_id="s1")}
    assert by_type[ENTRY_SUPERVISOR_DECISION]["role_source"] == "supervisor"
    assert "approve A" in by_type[ENTRY_SUPERVISOR_DECISION]["content"]
    assert by_type[ENTRY_HALLUCINATION_FLAG]["role_source"] == "supervisor"
    assert "claim-3" in by_type[ENTRY_HALLUCINATION_FLAG]["content"]
    assert by_type[ENTRY_FAULT_EVENT]["role_source"] == "control_plane"
    assert "api_timeout" in by_type[ENTRY_FAULT_EVENT]["content"]


# --- R22.3 live progress info -----------------------------------------------
def test_progress_starts_empty(run_log: RunLog) -> None:
    assert run_log.get_progress("s1") is None


def test_update_progress_records_all_fields(run_log: RunLog) -> None:
    snap = run_log.update_progress(
        "s1", cycle_seq=3, active_role="executor", task_state="RUNNING", budget_consumed=12.5
    )
    assert snap.cycle_seq == 3
    assert snap.active_role == "executor"
    assert snap.task_state == "RUNNING"
    assert snap.budget_consumed == 12.5
    assert snap.updated_at  # millisecond stamp present
    assert run_log.get_progress("s1") == snap


def test_update_progress_merges_partial_updates(run_log: RunLog) -> None:
    run_log.update_progress(
        "s1", cycle_seq=1, active_role="executor", task_state="RUNNING", budget_consumed=1.0
    )
    snap = run_log.update_progress("s1", cycle_seq=2)
    # changed field updates; unchanged fields carry over
    assert snap.cycle_seq == 2
    assert snap.active_role == "executor"
    assert snap.task_state == "RUNNING"
    assert snap.budget_consumed == 1.0


def test_update_progress_refreshes_timestamp(run_log: RunLog) -> None:
    first = run_log.update_progress("s1", cycle_seq=1)
    second = run_log.update_progress("s1", active_role="supervisor")
    assert second.updated_at >= first.updated_at


# --- R22.4 state-change records ---------------------------------------------
def test_record_state_change_captures_prev_and_new(run_log: RunLog) -> None:
    run_log.record_state_change("s1", prev_state="RUNNING", new_state="PAUSED")
    run_log.record_state_change("s1", prev_state="PENDING", new_state="RUNNING")

    rows = run_log.query(session_id="s1", entry_type=ENTRY_STATE_CHANGE)
    assert len(rows) == 2
    assert rows[0]["prev_state"] == "RUNNING"
    assert rows[0]["new_state"] == "PAUSED"
    assert rows[0]["ts_ms"]


# --- R22.5 retrieval filters ------------------------------------------------
def test_query_filters_by_role_source(run_log: RunLog) -> None:
    run_log.record("s1", entry_type="CYCLE", role_source="executor")
    run_log.record("s1", entry_type="CYCLE", role_source="supervisor")

    rows = run_log.query(session_id="s1", role_source="supervisor")
    assert len(rows) == 1
    assert rows[0]["role_source"] == "supervisor"


def test_query_filters_by_entry_type(run_log: RunLog) -> None:
    run_log.record_fault_event("s1", "boom")
    run_log.record_state_change("s1", prev_state="RUNNING", new_state="PAUSED")

    rows = run_log.query(session_id="s1", entry_type=ENTRY_FAULT_EVENT)
    assert len(rows) == 1
    assert rows[0]["entry_type"] == ENTRY_FAULT_EVENT


def test_query_filters_by_time_range_inclusive(run_log: RunLog) -> None:
    run_log.record("s1", entry_type="CYCLE", ts_ms="2024-01-01T00:00:00.000+00:00")
    run_log.record("s1", entry_type="CYCLE", ts_ms="2024-01-01T00:00:05.000+00:00")
    run_log.record("s1", entry_type="CYCLE", ts_ms="2024-01-01T00:00:10.000+00:00")

    rows = run_log.query(
        session_id="s1",
        start_ms="2024-01-01T00:00:05.000+00:00",
        end_ms="2024-01-01T00:00:10.000+00:00",
    )
    assert [r["ts_ms"] for r in rows] == [
        "2024-01-01T00:00:05.000+00:00",
        "2024-01-01T00:00:10.000+00:00",
    ]


def test_query_combines_filters_and_scopes_by_session(run_log: RunLog) -> None:
    run_log.record("s1", entry_type="CYCLE", role_source="executor")
    run_log.record("s2", entry_type="CYCLE", role_source="executor")

    rows = run_log.query(session_id="s1", role_source="executor", entry_type="CYCLE")
    assert len(rows) == 1
    assert all(r["session_id"] == "s1" for r in rows)


# --- R22.6 / R5.10 write-failure handling -----------------------------------
def test_write_failure_retains_entries_pauses_session_and_raises(
    db: sqlite3.Connection, run_log: RunLog
) -> None:
    _seed_session(db, "s1")
    # One successful entry that must survive the later failure.
    run_log.record("s1", entry_type="CYCLE", content="kept")

    # Inject a write failure: a BEFORE INSERT trigger that aborts run_log writes.
    db.execute(
        "CREATE TRIGGER trg_fail_run_log BEFORE INSERT ON run_log "
        "BEGIN SELECT RAISE(ABORT, 'injected run_log failure'); END;"
    )
    db.commit()

    with pytest.raises(RunLogWriteError) as exc:
        run_log.record("s1", entry_type="CYCLE", content="dropped")

    # R22.6: prior entry retained, failed entry not recorded.
    db.execute("DROP TRIGGER trg_fail_run_log")
    db.commit()
    rows = run_log.query(session_id="s1")
    contents = [r["content"] for r in rows]
    assert "kept" in contents
    assert "dropped" not in contents

    # R5.10 / R22.6: Work_Session paused, error reports the failure.
    assert exc.value.session_id == "s1"
    assert exc.value.paused is True
    status = db.execute(
        "SELECT status FROM work_sessions WHERE session_id = ?", ("s1",)
    ).fetchone()["status"]
    assert status == "PAUSED"


def test_write_failure_reports_unpaused_when_no_session_row(
    db: sqlite3.Connection, run_log: RunLog
) -> None:
    # No work_sessions row for s_missing -> pause UPDATE affects 0 rows.
    db.execute(
        "CREATE TRIGGER trg_fail_run_log BEFORE INSERT ON run_log "
        "BEGIN SELECT RAISE(ABORT, 'injected run_log failure'); END;"
    )
    db.commit()

    with pytest.raises(RunLogWriteError) as exc:
        run_log.record("s_missing", entry_type="CYCLE")
    assert exc.value.paused is False


def test_empty_session_id_rejected(run_log: RunLog) -> None:
    with pytest.raises(ValueError):
        run_log.record("", entry_type="CYCLE")
