"""Unit tests for the system entry point / component wiring (spec task 23.3).

These verify the deterministic assembly (:mod:`dual_ai_orchestrator.app`) ties
both planes into one cohesive, runnable MVP over a single SQLite connection and
that every core component is reachable through the entry point (no orphaned,
un-integrated code). They exercise the load-bearing control-panel surface end to
end against an in-memory database and the fake-adapter SAM2 fixture:

* the assembly wires every component named in :data:`WIRED_COMPONENTS` and is
  deterministic (R5.1 / R33.4);
* it creates the Project + version-1 Constitution (R1 / R2);
* it runs a minimal Cycle through the Orchestrator, writing the Run_Log and an
  atomic checkpoint, with the Decision_Ledger projecting the decision events
  (R5.4 / R6.4 / R33.4);
* it views the Run_Log and the four Ledger projections (R21.1 / R22.3 / R33.4);
* it triggers and disposes of one Incident through the deduplicating gateway,
  surfacing the four one-click options (R16.2 / R25.4);
* a "not-doing" action is force-escalated by the Permission_Gate, and the AI's
  Triage suggestion cannot override that hard guardrail (R25.8 / R31.8);
* the assembly layer imports no Provider SDK - the AI roles are reached only
  through the injected adapter abstraction (deterministic-assembly constraint);
* the dependency-free CLI control panel drives the same surface.

Everything runs on a fake-adapter backend; no real model is ever called.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.app.assembly import (
    WIRED_COMPONENTS,
    AppConfig,
    OrchestratorApp,
    build_app,
    build_sam2_app,
)
from dual_ai_orchestrator.app.cli import run_cli
from dual_ai_orchestrator.common.models import (
    Budget,
    CheckpointRef,
    ControlPlaneVerdict,
    DecisionRequest,
    Option,
    SupervisorDecision,
    TaskState,
    Triage,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationCategory,
    EscalationContext,
)
from dual_ai_orchestrator.control_plane.permission_gate import Action, ActionKind
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.ledger_projection import LedgerType

_PROJECT_ID = "sam2-memory-diagnosis"
_BUDGET = Budget(
    monthly_limit=500.0, project_limit=2000.0, daily_limit=100.0, hard_budget=2000.0
)


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = init_db(":memory:")
    try:
        yield c
    finally:
        c.close()


@pytest.fixture
def sam2(conn: sqlite3.Connection):
    """A fully-wired runnable SAM2 MVP app (project + constitution persisted)."""
    app, scenario = build_sam2_app(conn, persist=True)
    return app, scenario


def _decision_request() -> DecisionRequest:
    return DecisionRequest(
        current_objective="characterise SAM2 long-video memory degradation",
        completed="surveyed the memory-bank literature",
        decision_to_make="which non-GPU ablation to design first",
        options=[
            Option(option_id="A", description="frame-subsampling ablation"),
            Option(option_id="B", description="memory-bank capacity sweep"),
        ],
        evidence_per_option={"A": "cheap, isolates temporal stride", "B": "directly probes capacity"},
        cost_and_duration="~1 day, no GPU",
        reversibility="fully reversible (design only)",
        main_uncertainty="whether stride confounds capacity",
        recommended_choice="A",
        if_postponed="blocks the experiment-design stage",
    )


def _supervisor_decision(triage: Triage) -> SupervisorDecision:
    return SupervisorDecision(
        decision="proceed with ablation A",
        why="cheapest path that isolates the variable",
        missing_evidence="none for a design-only step",
        required_validation="Verifier review before the next stage",
        allowed_actions=["design_ablation"],
        forbidden_shortcuts=["running GPU experiments while the cluster is occupied"],
        confidence=0.8,
        escalate_to_human=False,
        triage=triage,
    )


# --- wiring / no-orphan guarantee -------------------------------------------
def test_sam2_app_wires_every_component(sam2) -> None:
    app, _ = sam2
    wired = app.wired_components()
    # Every declared component is present and, for the fully-configured SAM2
    # instance (roles + Supervisor provider), reachable (non-None).
    assert set(wired) == set(WIRED_COMPONENTS)
    missing = sorted(name for name, comp in wired.items() if comp is None)
    assert missing == [], f"orphaned/unreachable components: {missing}"


def test_build_app_is_deterministic(conn: sqlite3.Connection) -> None:
    config = AppConfig(project_id=_PROJECT_ID, budget=_BUDGET)
    app_a = build_app(conn, config)
    app_b = build_app(conn, config)
    # Same wired surface regardless of when it is assembled.
    assert set(app_a.wired_components()) == set(app_b.wired_components())
    # Without a Supervisor Provider the optional cognitive components resolve to
    # None but their keys remain present (introspectable, not orphaned).
    wired = app_a.wired_components()
    for optional in ("evidence_firewall", "verifier_role", "verification_orchestrator"):
        assert optional in wired
        assert wired[optional] is None


def test_assembly_imports_no_provider_sdk() -> None:
    """The control-plane assembly must not import any Provider SDK (deterministic).

    The AI roles are reached only through the injected adapter abstraction, so
    the assembly module's source must not import a concrete provider SDK module.
    """
    import inspect

    from dual_ai_orchestrator.app import assembly

    source = inspect.getsource(assembly)
    for sdk in ("import openai", "import anthropic", "from openai", "from anthropic"):
        assert sdk not in source, f"assembly must not import a Provider SDK ({sdk!r})"


# --- project / constitution creation ----------------------------------------
def test_sam2_app_creates_project_and_constitution(sam2) -> None:
    app, scenario = sam2
    row = app.conn.execute(
        "SELECT project_id FROM projects WHERE project_id = ?", (scenario.project_id,)
    ).fetchone()
    assert row is not None
    constitution = app.constitution_service.active_constitution(scenario.project_id)
    assert constitution is not None
    # GPU-occupied invariant carried through the canonical service (R2.4 / R25.5).
    assert constitution.resource_constraints.allow_gpu is False


# --- minimal Cycle end to end ------------------------------------------------
def test_minimal_cycle_records_run_log_and_decision_ledger(sam2) -> None:
    app, _ = sam2

    started = app.start_work_session(session_id="s1")
    assert started.ok is True
    assert started.active_role == "executor"
    session = started.session

    # Drive one decision through the Orchestrator: request -> supervisor decision.
    submit = app.orchestrator.submit_decision_request(
        _decision_request(), task_id="t1", session_id="s1"
    )
    assert submit.accepted is True
    applied = app.orchestrator.apply_supervisor_decision(
        _supervisor_decision(Triage.AUTO_DECIDE), task_id="t1", session_id="s1"
    )
    assert applied.accepted is True
    assert applied.resumed_executor is True

    # Complete the Cycle: writes the Run_Log marker + an atomic checkpoint.
    outcome = app.orchestrator.complete_cycle(session)
    assert outcome.ok is True
    assert outcome.checkpoint_id is not None

    # R22: the Run_Log time-series is viewable and non-empty.
    entries = app.view_run_log("s1")
    assert entries, "expected Run_Log entries after a completed Cycle"

    # R33.4: the Decision_Ledger projects the decision events.
    ledgers = app.view_ledgers()
    assert set(ledgers) == set(LedgerType)
    decision_types = {e.event_type.value for e in ledgers[LedgerType.DECISION]}
    assert "DECISION_REQUESTED" in decision_types
    assert "DECISION_APPROVED" in decision_types


def test_second_start_is_rejected_while_running(sam2) -> None:
    app, _ = sam2
    first = app.start_work_session(session_id="s1")
    assert first.ok is True
    second = app.start_work_session(session_id="s2")
    assert second.ok is False  # R5.8: only one running Work_Session per project


# --- stop / resume control ---------------------------------------------------
def test_stop_then_resume_session(sam2) -> None:
    app, _ = sam2
    app.start_work_session(session_id="s1")
    stopped = app.stop_work_session("s1")
    assert stopped.ok is True
    assert stopped.status == "PAUSED"
    resumed = app.resume_work_session("s1")
    assert resumed.ok is True
    assert resumed.status == "RUNNING"


# --- incident trigger + disposition through the gateway ----------------------
def test_trigger_and_dispose_incident(sam2) -> None:
    app, scenario = sam2
    ctx = EscalationContext(
        project_id=scenario.project_id,
        task_id="t1",
        failure_category="balance_exhausted",
        what_happened="provider returned insufficient-balance",
        what_completed="literature survey complete",
        irreversible_occurred=False,
        system_status="paused",
        suggested_human_action="top up the budget",
        safe_resume_point=CheckpointRef(
            checkpoint_id="ckpt-1", session_id="s1", cycle_seq=0
        ),
        escalation_category=EscalationCategory.BUDGET_HARD_STOP,
        cause_signature="balance_exhausted:provider=fake",
        current_task_state=TaskState.RUNNING,
    )

    outcome = app.escalate(ctx)
    assert outcome.is_new is True
    # The four one-click options are surfaced (R16.2 / R25.4).
    options = app.incident_options(outcome)
    assert len(options) == 4

    # The Incident projects into the read-only Incident_Ledger (R16.5 / R33.4).
    incident_entries = app.view_ledger(LedgerType.INCIDENT)
    created = [e for e in incident_entries if e.event_type.value == "INCIDENT_CREATED"]
    assert len(created) == 1

    # A duplicate trigger for the same key attaches rather than creating a new one.
    dup = app.escalate(ctx)
    assert dup.is_new is False
    assert dup.incident_id == outcome.incident_id

    # Disposing the Incident records INCIDENT_RESOLVED, freeing the key.
    resolved = app.resolve_incident(outcome.incident_id, resolution="topped up")
    assert resolved.event_type.value == "INCIDENT_RESOLVED"
    reescalated = app.escalate(ctx)
    assert reescalated.is_new is True
    assert reescalated.incident_id != outcome.incident_id


# --- permission gate hard guardrail (not-doing actions) ----------------------
def test_not_doing_action_force_escalates(sam2) -> None:
    app, _ = sam2
    outcome = app.gate_not_doing_action(ActionKind.PAPER_SUBMISSION)
    assert outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION
    assert outcome.allowed is False


def test_ai_triage_cannot_override_hard_guardrail(sam2) -> None:
    app, scenario = sam2
    # Even when the Supervisor (AI) suggests AUTO_DECIDE, the Permission_Gate's
    # P4 ruling on a paper submission forces ESCALATE_HUMAN (R31.8).
    action = Action(
        action_id="act-submit",
        project_id=scenario.project_id,
        kind=ActionKind.PAPER_SUBMISSION,
        description="submit the paper",
    )
    resolution = app.resolve_triage(_supervisor_decision(Triage.AUTO_DECIDE), action)
    assert resolution.triage is Triage.ESCALATE_HUMAN
    assert (
        resolution.gate_outcome.control_plane_verdict
        is ControlPlaneVerdict.FORCE_ESCALATION
    )


# --- crash-recovery coordinator wired and reachable --------------------------
def test_recover_after_completed_cycle_resumes_from_next_cycle(sam2) -> None:
    app, _ = sam2
    started = app.start_work_session(session_id="s1")
    app.orchestrator.complete_cycle(started.session)

    plan = app.recover("s1", probe=lambda key, phase: None)
    # A complete checkpoint exists from the cycle; recovery resumes from the next.
    assert plan.recovered is True
    assert plan.resume_from_cycle == (plan.last_persisted_cycle or 0) + 1


# --- CLI control panel -------------------------------------------------------
def test_cli_bootstrap_gate_and_ledgers(tmp_path, capsys) -> None:
    db = str(tmp_path / "orchestrator.db")

    assert run_cli(["--db", db, "bootstrap-sam2"]) == 0
    capsys.readouterr()

    # Start a session against the persisted project.
    rc = run_cli(["--db", db, "start-session", "--project", _PROJECT_ID, "--session", "s1"])
    assert rc == 0
    capsys.readouterr()

    # View the four Ledger projections.
    assert run_cli(["--db", db, "ledgers", "--project", _PROJECT_ID]) == 0
    capsys.readouterr()

    # Gate a not-doing action -> force escalation (exit 0, verdict surfaced).
    assert run_cli(["--db", db, "gate", "--project", _PROJECT_ID, "--kind", "PAPER_SUBMISSION"]) == 0
    out = capsys.readouterr().out
    assert "FORCE_ESCALATION" in out


def test_cli_unknown_action_kind_is_rejected(tmp_path, capsys) -> None:
    db = str(tmp_path / "orchestrator.db")
    run_cli(["--db", db, "bootstrap-sam2"])
    capsys.readouterr()
    rc = run_cli(["--db", db, "gate", "--project", _PROJECT_ID, "--kind", "NOT_A_KIND"])
    assert rc == 2
    assert "unknown action kind" in capsys.readouterr().out
