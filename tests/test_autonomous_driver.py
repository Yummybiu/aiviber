"""End-to-end tests for the autonomous cognitive cycle driver.

Feature: aiviber-ide-decision-bridge (polish round — close the self-running loop)

Drives the real spec roles (Executor / Supervisor) through the Orchestrator loop
with deterministic fake adapters, verifying:
* a non-fork action Cycle advances and records progress;
* a fork Decision_Request flows Executor → Supervisor → PermissionGate → apply,
  AUTO_DECIDE for a benign (P0/P1/P2) action;
* a P3/P4 decision is force-escalated by the PermissionGate even when the
  Supervisor suggests AUTO_DECIDE (first principle), pausing the loop.
"""

from __future__ import annotations

import json

from dual_ai_orchestrator.cognitive_plane.autonomous_driver import AutonomousCycleDriver
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import EvidenceFirewall
from dual_ai_orchestrator.cognitive_plane.executor import ExecutorRole
from dual_ai_orchestrator.cognitive_plane.orchestrator import Orchestrator
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    VerificationOrchestrator,
)
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    Project,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    Triage,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import EscalationGateway
from dual_ai_orchestrator.control_plane.permission_gate import PermissionGate
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.persistence.ledger_projection import LedgerProjection, LedgerType
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
def _project() -> Project:
    return Project(
        project_id="p1",
        goal="自动写一篇论文",
        field="ML",
        artifact_type="paper_draft",
        executor_provider=ProviderRef(provider="kiro", model="x"),
        supervisor_provider=ProviderRef(provider="deepseek", model="v4"),
    )


def _constitution() -> ProjectConstitution:
    return ProjectConstitution(
        version=1,
        identity="研究者",
        central_question="问题?",
        primary_claim="主张",
        publication_target="ICML",
        ethics_policy="无",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.INTERPRETATION),
        priority=["a"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )


def _action_json(desc: str) -> str:
    return json.dumps({"narrative": desc, "action": {"description": desc, "kind": "reading"}})


def _decision_request_json(decision_to_make: str) -> str:
    return json.dumps(
        {
            "narrative": "走到决策分叉",
            "decision_request": {
                "current_objective": "推进论文",
                "completed": "已完成文献综述",
                "decision_to_make": decision_to_make,
                "options": [
                    {"option_id": "A", "description": "方案A"},
                    {"option_id": "B", "description": "方案B"},
                ],
                "evidence_per_option": {"A": "证据A", "B": "证据B"},
                "cost_and_duration": "1天",
                "reversibility": "可逆",
                "main_uncertainty": "不确定性X",
                "recommended_choice": "A",
                "if_postponed": "延后影响小",
            },
        }
    )


def _supervisor_json(triage: Triage = Triage.AUTO_DECIDE) -> str:
    return json.dumps(
        {
            "decision": "采用方案A",
            "why": "证据更充分",
            "missing_evidence": "",
            "required_validation": "",
            "allowed_actions": ["实现A"],
            "forbidden_shortcuts": [],
            "confidence": 0.85,
            "escalate_to_human": triage is Triage.ESCALATE_HUMAN,
            "triage": triage.value,
        }
    )


def _build(exec_responses, sup_responses):
    conn = init_db(":memory:")
    orch = Orchestrator(conn, project_id="p1")
    executor = ExecutorRole(FakeProviderAdapter(scripted_responses=exec_responses))
    supervisor = SupervisorRole(FakeProviderAdapter(scripted_responses=sup_responses))
    gateway = EscalationGateway(EventStore(conn))
    driver = AutonomousCycleDriver(
        orch,
        executor_role=executor,
        supervisor_role=supervisor,
        escalation_gateway=gateway,
    )
    start = orch.start_work_session("p1", iteration_limit=5)
    assert start.ok
    return orch, driver, start.session


def test_action_then_auto_decide_runs_two_cycles() -> None:
    exec_responses = [
        _action_json("做文献综述"),
        _decision_request_json("run experiment for baseline"),  # P2 → AUTO_DECIDE allowed
    ]
    sup_responses = [_supervisor_json(Triage.AUTO_DECIDE)]
    orch, driver, session = _build(exec_responses, sup_responses)

    result = driver.run(session, _project(), _constitution(), max_cycles=2)

    assert result.session.completed_cycles == 2
    assert len(result.cycles) == 2
    assert result.cycles[0].kind == "action"
    assert result.cycles[1].kind == "decision"
    assert result.cycles[1].triage is Triage.AUTO_DECIDE
    assert not result.escalated


def test_p4_decision_force_escalates_even_if_supervisor_auto_decides() -> None:
    # Executor proposes a P4 (publish) decision; Supervisor *suggests* AUTO_DECIDE,
    # but the PermissionGate must force ESCALATE_HUMAN (first principle).
    exec_responses = [_decision_request_json("publish the paper externally")]
    sup_responses = [_supervisor_json(Triage.AUTO_DECIDE)]
    orch, driver, session = _build(exec_responses, sup_responses)

    result = driver.run(session, _project(), _constitution(), max_cycles=5)

    assert result.escalated is True
    assert result.cycles[-1].triage is Triage.ESCALATE_HUMAN
    assert result.cycles[-1].permission_level in ("P3", "P4")
    # The loop paused rather than running all 5 cycles.
    assert result.session.completed_cycles == 1
    # An Incident was created and is discoverable via the incident ledger,
    # resolvable through the same channel as the MCP bridge.
    assert result.incident_id is not None
    assert result.cycles[-1].incident_id == result.incident_id


def test_request_evidence_path() -> None:
    exec_responses = [_decision_request_json("run experiment for baseline")]
    sup_responses = [_supervisor_json(Triage.REQUEST_EVIDENCE)]
    orch, driver, session = _build(exec_responses, sup_responses)

    result = driver.run(session, _project(), _constitution(), max_cycles=1)

    assert result.cycles[0].triage is Triage.REQUEST_EVIDENCE
    assert not result.escalated


# --- Verifier (B') in the autonomous loop -----------------------------------
def _action_with_claim_json(desc: str, statement: str, *, high_risk: bool = False) -> str:
    """Executor non-fork action that also asserts a load-bearing claim with the
    full Verifier_Package whitelist evidence so the Evidence Firewall can build
    a package."""
    return json.dumps(
        {
            "narrative": desc,
            "action": {"description": desc, "kind": "experiment"},
            "claim": {
                "statement": statement,
                "level": ClaimLevel.MECHANISM_HYPOTHESIS.value,
                "high_risk": high_risk,
                "evidence": {
                    "raw_evidence_references": ["res://run/42"],
                    "experiment_configs": ["cfg://baseline.yaml"],
                    "result_hashes": ["abc123"],
                    "statistical_summaries": {"acc": 0.81},
                    "relevant_citations": ["[1]"],
                    "known_limitations": ["small sample"],
                    "requested_verdict_schema": {"verdict": "string"},
                },
            },
        }
    )


def _verifier_json(verdict: str = "supported") -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "simpler_explanations": "可能是数据泄漏",
            "falsification_condition": "在干净划分上重测仍成立",
            "proven_claim_level": ClaimLevel.INTERPRETATION.value,
        }
    )


def _build_with_verifier(exec_responses, ver_responses):
    conn = init_db(":memory:")
    orch = Orchestrator(conn, project_id="p1")
    executor = ExecutorRole(FakeProviderAdapter(scripted_responses=exec_responses))
    supervisor = SupervisorRole(FakeProviderAdapter(scripted_responses=[]))
    verifier = VerifierRole(FakeProviderAdapter(scripted_responses=ver_responses))
    events = EventStore(conn)
    gateway = EscalationGateway(events)
    firewall = EvidenceFirewall(ProviderRef(provider="deepseek", model="v4"))
    verification = VerificationOrchestrator(
        evidence_firewall=firewall,
        verifier_role=verifier,
        event_store=events,
        project_id="p1",
        escalation_gateway=gateway,
    )
    driver = AutonomousCycleDriver(
        orch,
        executor_role=executor,
        supervisor_role=supervisor,
        escalation_gateway=gateway,
        verification_orchestrator=verification,
    )
    start = orch.start_work_session("p1", iteration_limit=5)
    assert start.ok
    return orch, driver, start.session


def test_claim_supported_proceeds() -> None:
    exec_responses = [_action_with_claim_json("跑了基线实验", "方法X超过基线Y")]
    orch, driver, session = _build_with_verifier(exec_responses, [_verifier_json("supported")])

    result = driver.run(session, _project(), _constitution(), max_cycles=1)

    assert result.cycles[0].kind == "action"
    assert result.cycles[0].verifier_disposition == "PROCEED"
    assert not result.escalated


def test_claim_contradicted_escalates_with_incident() -> None:
    exec_responses = [_action_with_claim_json("跑了基线实验", "方法X远超基线Y")]
    orch, driver, session = _build_with_verifier(
        exec_responses, [_verifier_json("contradicted")]
    )

    result = driver.run(session, _project(), _constitution(), max_cycles=5)

    # A contradicted verdict forces escalation (academic-integrity risk).
    assert result.escalated is True
    assert result.cycles[-1].verifier_disposition == "ESCALATION"
    assert result.cycles[-1].triage is Triage.ESCALATE_HUMAN
    assert result.incident_id is not None
    # The loop paused at the unverified claim rather than running all cycles.
    assert result.session.completed_cycles == 1


def test_claim_insufficient_evidence_requests_correction() -> None:
    exec_responses = [_action_with_claim_json("跑了基线实验", "方法X略优")]
    orch, driver, session = _build_with_verifier(
        exec_responses, [_verifier_json("insufficient_evidence")]
    )

    result = driver.run(session, _project(), _constitution(), max_cycles=1)

    # A non-contradicting, low-risk problem becomes a correction (not escalation).
    assert result.cycles[0].verifier_disposition == "CORRECTION"
    assert result.cycles[0].triage is Triage.REQUEST_EVIDENCE
    assert not result.escalated


def test_action_without_claim_skips_verifier() -> None:
    """An action with no claim never invokes the Verifier (backward compatible)."""
    exec_responses = [_action_json("做文献综述")]
    orch, driver, session = _build_with_verifier(exec_responses, [])

    result = driver.run(session, _project(), _constitution(), max_cycles=1)

    assert result.cycles[0].verifier_disposition is None
    assert not result.escalated


def test_correction_directive_reaches_next_executor_advance() -> None:
    """After a CORRECTION, the Verifier directive is fed into the next Executor step.

    This closes the verify→revise loop (R9.4): cycle 1 asserts a claim the
    Verifier finds insufficient → CORRECTION; cycle 2's Executor prompt must
    carry the correction directive so it revises before continuing.
    """
    conn = init_db(":memory:")
    orch = Orchestrator(conn, project_id="p1")
    exec_adapter = FakeProviderAdapter(
        scripted_responses=[
            _action_with_claim_json("跑了基线实验", "方法X略优"),  # cycle1 → CORRECTION
            _action_json("根据修正补了消融实验"),  # cycle2 (revised step)
        ]
    )
    executor = ExecutorRole(exec_adapter)
    supervisor = SupervisorRole(FakeProviderAdapter(scripted_responses=[]))
    verifier = VerifierRole(
        FakeProviderAdapter(scripted_responses=[_verifier_json("insufficient_evidence")])
    )
    events = EventStore(conn)
    gateway = EscalationGateway(events)
    firewall = EvidenceFirewall(ProviderRef(provider="deepseek", model="v4"))
    verification = VerificationOrchestrator(
        evidence_firewall=firewall,
        verifier_role=verifier,
        event_store=events,
        project_id="p1",
        escalation_gateway=gateway,
    )
    driver = AutonomousCycleDriver(
        orch,
        executor_role=executor,
        supervisor_role=supervisor,
        escalation_gateway=gateway,
        verification_orchestrator=verification,
    )
    start = orch.start_work_session("p1", iteration_limit=5)
    assert start.ok

    result = driver.run(start.session, _project(), _constitution(), max_cycles=2)

    assert result.cycles[0].verifier_disposition == "CORRECTION"
    # The SECOND executor call's prompt must carry the correction directive.
    second_call = exec_adapter.calls[1]
    prompt = second_call["prompt"]
    directive = prompt.context.get("correction_directive", "")
    assert directive  # non-empty
    assert "复核" in prompt.user or "修正" in prompt.user
    # And the directive is consumed once — a third advance (if any) would be clean.
    assert driver._pending_directive == ""
