"""Unit tests for the Orchestrator (spec tasks 14.1 / 14.3 / 14.5 / 14.7).

Covers, against a real on-disk SQLite database, the deterministic
loop-orchestration and structured-request-validation contract of Requirements
5, 6 and 7:

* 14.1 (R5.1/R5.4/R5.6/R5.7/R5.8/R5.10) - Work_Session start with the Executor
  active, rejection of a second start while one is running, the Cycle loop that
  continues until the Iteration_Limit and then pauses to the awaiting-human
  state, and per-Cycle Run_Log + atomic checkpoint writes.
* 14.3 (R6.1-R6.4) - Decision_Request field validation, rejection without
  handoff/ledger entry on a missing field, and Decision_Ledger record + handoff
  on a complete request.
* 14.5 (R6.5/R25.1) - interception of non-structured Executor->User queries.
* 14.7 (R7.6/R5.3/R7.7) - Supervisor_Decision field validation, no-resume on a
  missing field, AUTO_DECIDE -> Directive + resume, and Decision_Ledger record
  with Triage/confidence/rationale.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.cognitive_plane.orchestrator import (
    DECISION_REQUEST_REQUIRED_FIELDS,
    SUPERVISOR_DECISION_REQUIRED_FIELDS,
    CycleStep,
    Orchestrator,
)
from dual_ai_orchestrator.common.models import (
    DecisionRequest,
    EventType,
    Option,
    SupervisorDecision,
    Triage,
    WorkSession,
)
from dual_ai_orchestrator.persistence import init_db
from dual_ai_orchestrator.persistence.ledger_projection import LedgerProjection, LedgerType

_PROJECT = "proj-1"


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def orch(db: sqlite3.Connection) -> Orchestrator:
    return Orchestrator(db, project_id=_PROJECT, constitution_version=1)


def _seed_project(conn: sqlite3.Connection, *, iteration_limit: int = 20) -> None:
    conn.execute(
        """
        INSERT INTO projects
            (project_id, goal, field, artifact_type, iteration_limit,
             executor_provider, supervisor_provider, verifier_provider, created_at)
        VALUES (?, 'g', 'f', 'paper', ?, 'pa', 'pb', NULL, '2024-01-01T00:00:00.000+00:00')
        """,
        (_PROJECT, iteration_limit),
    )
    conn.commit()


def _seed_session(
    conn: sqlite3.Connection,
    *,
    session_id: str = "sess-x",
    status: str = "RUNNING",
    completed_cycles: int = 0,
    iteration_limit: int = 3,
) -> WorkSession:
    conn.execute(
        """
        INSERT INTO work_sessions
            (session_id, project_id, status, completed_cycles, iteration_limit, updated_at)
        VALUES (?, ?, ?, ?, ?, '2024-01-01T00:00:00.000+00:00')
        """,
        (session_id, _PROJECT, status, completed_cycles, iteration_limit),
    )
    conn.commit()
    return WorkSession(
        session_id=session_id,
        project_id=_PROJECT,
        status=status,
        completed_cycles=completed_cycles,
        iteration_limit=iteration_limit,
    )


def _full_decision_request() -> DecisionRequest:
    return DecisionRequest(
        current_objective="diagnose SAM2 memory failure",
        completed="ran baseline",
        decision_to_make="which ablation next",
        options=[Option(option_id="A", description="ablate memory bank")],
        evidence_per_option={"A": "prior run shows drift"},
        cost_and_duration="2h",
        reversibility="reversible",
        main_uncertainty="confounds",
        recommended_choice="A",
        if_postponed="blocks progress",
    )


def _full_supervisor_decision(triage: Triage = Triage.AUTO_DECIDE) -> SupervisorDecision:
    return SupervisorDecision(
        decision="proceed with A",
        why="low risk and reversible",
        missing_evidence="",
        required_validation="sanity check",
        allowed_actions=["run ablation A"],
        forbidden_shortcuts=["skip baseline"],
        confidence=0.8,
        escalate_to_human=False,
        triage=triage,
    )


# ---------------------------------------------------------------------------
# 14.1 - start_work_session (R5.1 / R5.8)
# ---------------------------------------------------------------------------
def test_start_sets_executor_active_and_running(db, orch) -> None:
    _seed_project(db, iteration_limit=10)
    result = orch.start_work_session(_PROJECT)
    assert result.ok is True
    assert result.active_role == "executor"  # R5.1
    assert result.session.status == "RUNNING"
    assert result.session.iteration_limit == 10  # read from projects row
    # session persisted
    assert orch.get_session(result.session.session_id).status == "RUNNING"


def test_start_uses_explicit_iteration_limit_without_project_row(db, orch) -> None:
    result = orch.start_work_session(_PROJECT, iteration_limit=5)
    assert result.ok is True
    assert result.session.iteration_limit == 5


def test_second_start_rejected_when_running_session_exists(db, orch) -> None:
    _seed_session(db, session_id="sess-running", status="RUNNING")
    result = orch.start_work_session(_PROJECT, iteration_limit=5)  # R5.8
    assert result.ok is False
    assert result.session.session_id == "sess-running"
    assert "already has a running" in result.message


def test_start_allowed_when_prior_session_paused(db, orch) -> None:
    _seed_session(db, session_id="sess-old", status="PAUSED")
    result = orch.start_work_session(_PROJECT, iteration_limit=5)
    assert result.ok is True
    assert result.session.session_id != "sess-old"


# ---------------------------------------------------------------------------
# 14.1 - complete_cycle + loop (R5.4 / R5.6 / R5.7 / R24.1)
# ---------------------------------------------------------------------------
def test_complete_cycle_writes_run_log_and_checkpoint(db, orch) -> None:
    session = _seed_session(db, iteration_limit=3, completed_cycles=0)
    outcome = orch.complete_cycle(
        session,
        CycleStep(
            decision_request=_full_decision_request(),
            supervisor_decision=_full_supervisor_decision(),
            run_log_note="cycle 0",
        ),
    )
    assert outcome.ok is True
    assert outcome.session.completed_cycles == 1
    assert outcome.should_continue is True  # below limit -> R5.6
    assert outcome.checkpoint_id is not None  # R24.1
    # R5.4: Run_Log carries the cycle, decision request and supervisor decision.
    rows = orch._run_log.query(session_id=session.session_id)
    types = {r["entry_type"] for r in rows}
    assert {"CYCLE", "DECISION_REQUEST", "SUPERVISOR_DECISION"} <= types
    # checkpoint is complete and recoverable
    ckpt = orch._checkpoints.load_latest_checkpoint(session.session_id)
    assert ckpt is not None and ckpt.cycle_seq == 0


def test_loop_runs_until_iteration_limit_then_pauses_needs_human(db, orch) -> None:
    session = _seed_session(db, iteration_limit=3, completed_cycles=0)

    def step(_sess: WorkSession, seq: int) -> CycleStep:
        return CycleStep(run_log_note=f"cycle {seq}")

    final = orch.run_cycles(session, step)
    # R5.6/R5.7: exactly iteration_limit cycles completed, then paused to await human.
    assert final.completed_cycles == 3
    assert final.status == "NEEDS_HUMAN"
    assert orch.get_session(session.session_id).status == "NEEDS_HUMAN"


def test_loop_stops_on_cooperative_stop_request(db, orch) -> None:
    session = _seed_session(db, iteration_limit=10, completed_cycles=0)
    stops = {"n": 0}

    def stop_requested() -> bool:
        # request a stop after the first cycle completes
        return stops["n"] >= 1

    def step(_sess: WorkSession, seq: int) -> CycleStep:
        stops["n"] += 1
        return CycleStep(run_log_note=f"cycle {seq}")

    final = orch.run_cycles(session, step, stop_requested=stop_requested)
    assert final.completed_cycles == 1  # only one cycle ran before the stop
    assert final.status == "PAUSED"  # cooperative stop at the boundary (R21.1)


def test_loop_does_not_exceed_limit_when_started_below(db, orch) -> None:
    session = _seed_session(db, iteration_limit=2, completed_cycles=1)

    def step(_sess: WorkSession, seq: int) -> CycleStep:
        return CycleStep(run_log_note=f"cycle {seq}")

    final = orch.run_cycles(session, step)
    assert final.completed_cycles == 2  # never exceeds Iteration_Limit
    assert final.status == "NEEDS_HUMAN"


# ---------------------------------------------------------------------------
# 14.3 - submit_decision_request (R6.2 / R6.3 / R6.4)
# ---------------------------------------------------------------------------
def test_complete_decision_request_recorded_and_forwarded(db, orch) -> None:
    result = orch.submit_decision_request(_full_decision_request(), task_id="t1")
    assert result.accepted is True
    assert result.forwarded_to_supervisor is True  # R6.4
    assert result.ledger_event is not None
    assert result.ledger_event.event_type is EventType.DECISION_REQUESTED
    # recorded to the Decision_Ledger projection
    ledger = LedgerProjection(db)
    entries = ledger.project(LedgerType.DECISION, project_id=_PROJECT)
    assert any(e.event_type is EventType.DECISION_REQUESTED for e in entries)


@pytest.mark.parametrize("missing", DECISION_REQUEST_REQUIRED_FIELDS)
def test_incomplete_decision_request_rejected_not_forwarded_not_ledgered(
    db, orch, missing: str
) -> None:
    payload = _full_decision_request().model_dump()
    del payload[missing]  # R6.3 / Property 4: drop a required field
    result = orch.submit_decision_request(payload)
    assert result.accepted is False
    assert result.forwarded_to_supervisor is False  # not forwarded
    assert result.ledger_event is None  # no formal ledger entry
    assert missing in result.missing_fields
    # nothing written to the Decision_Ledger
    ledger = LedgerProjection(db)
    entries = ledger.project(LedgerType.DECISION, project_id=_PROJECT)
    assert all(e.event_type is not EventType.DECISION_REQUESTED for e in entries)


def test_decision_request_accepts_validated_model_instance(db, orch) -> None:
    result = orch.submit_decision_request(_full_decision_request())
    assert result.accepted is True


# ---------------------------------------------------------------------------
# 14.5 - intercept_user_query (R6.5 / R25.1)
# ---------------------------------------------------------------------------
def test_user_query_intercepted_and_blocked(orch) -> None:
    result = orch.intercept_user_query("Hey user, which option do you prefer?")
    assert result.intercepted is True  # R6.5
    assert result.delivered_to_user is False  # never reaches the User
    assert "Decision_Request" in result.message  # told to re-submit structured


# ---------------------------------------------------------------------------
# 14.7 - apply_supervisor_decision (R7.6 / R5.3 / R7.7)
# ---------------------------------------------------------------------------
def test_auto_decide_resumes_executor_with_directive(db, orch) -> None:
    result = orch.apply_supervisor_decision(
        _full_supervisor_decision(Triage.AUTO_DECIDE), task_id="t1"
    )
    assert result.accepted is True
    assert result.triage is Triage.AUTO_DECIDE
    assert result.resumed_executor is True  # R5.3
    assert result.directive is not None
    # R7.7: recorded to the Decision_Ledger with triage + confidence + rationale.
    assert result.ledger_event.event_type is EventType.DECISION_APPROVED
    payload = result.ledger_event.payload_json
    assert payload["triage"] == "AUTO_DECIDE"
    assert payload["confidence"] == pytest.approx(0.8)
    assert payload["rationale"]


def test_request_evidence_recorded_but_not_resumed(db, orch) -> None:
    result = orch.apply_supervisor_decision(
        _full_supervisor_decision(Triage.REQUEST_EVIDENCE)
    )
    assert result.accepted is True
    assert result.resumed_executor is False
    assert result.ledger_event.event_type is EventType.EVIDENCE_REQUIRED


def test_escalate_human_flagged_and_recorded(db, orch) -> None:
    result = orch.apply_supervisor_decision(
        _full_supervisor_decision(Triage.ESCALATE_HUMAN)
    )
    assert result.accepted is True
    assert result.escalated is True
    assert result.resumed_executor is False
    assert result.ledger_event.event_type is EventType.HUMAN_ESCALATED


@pytest.mark.parametrize("missing", SUPERVISOR_DECISION_REQUIRED_FIELDS)
def test_incomplete_supervisor_decision_rejected_no_resume(db, orch, missing: str) -> None:
    payload = _full_supervisor_decision().model_dump()
    # ``triage`` is an enum -> dump to its value for a faithful raw payload.
    payload["triage"] = payload["triage"] if isinstance(payload["triage"], str) else "AUTO_DECIDE"
    del payload[missing]  # R7.6 / Property 5: drop a required field
    result = orch.apply_supervisor_decision(payload)
    assert result.accepted is False
    assert result.resumed_executor is False  # not resumed
    assert result.ledger_event is None
    assert missing in result.missing_fields


def test_supervisor_decision_accepts_validated_model_instance(db, orch) -> None:
    result = orch.apply_supervisor_decision(_full_supervisor_decision())
    assert result.accepted is True
