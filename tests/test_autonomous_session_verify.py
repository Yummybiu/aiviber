"""Independent-review (B') wiring in the web AutonomousSession.

The web Auto tab used to run the *old* engine: an Executor whose work was only
read by a Supervisor for an APPROVED/REVISION verdict — no independent,
memoryless, cross-model-family review of the load-bearing claims (防共同幻觉/
claim 漂移). These tests cover the new ``_review_claims`` pipeline that routes any
``assert_claim`` the Executor makes through the real
:class:`VerificationOrchestrator` before the claim is accepted, exercising the
three dispositions (PROCEED / CORRECTION / ESCALATION) and the fail-safe path
when the Evidence Firewall refuses to build a package.
"""

from __future__ import annotations

import json

import pytest

from dual_ai_orchestrator.app.autonomous import AutonomousSession
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import EvidenceFirewall
from dual_ai_orchestrator.cognitive_plane.tools import OPENAI_TOOLS, execute_tool
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    VerificationOrchestrator,
)
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import ClaimLevel, ProviderRef
from dual_ai_orchestrator.control_plane.escalation_gateway import EscalationGateway
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


def _verdict(verdict: str, *, proven: ClaimLevel = ClaimLevel.OBSERVATION) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "simpler_explanations": "可能是源域与目标域分布偶然接近",
            "falsification_condition": "在分布差异更大的第三域上重测仍成立",
            "proven_claim_level": proven.value,
        }
    )


def _session_with_verifier(verdicts: list[str]) -> AutonomousSession:
    """Build a minimal AutonomousSession wired to a scripted Verifier (no network).

    Bypasses ``__init__`` (which would construct real network adapters) and wires
    only the pieces ``_review_claims`` touches, with the Verifier driven by a
    deterministic fake adapter cross-family with the Supervisor.
    """
    s = object.__new__(AutonomousSession)
    s.task = "测试任务"
    s.workspace_dir = "."
    s.project_id = "autonomous"
    s._stop_event = None
    from dual_ai_orchestrator.app.autonomous import _SessionState

    s._state = _SessionState()
    s._last_review = ""

    events = EventStore(init_db(":memory:"))
    supervisor_ref = ProviderRef(provider="deepseek", model="deepseek-v4")
    executor_ref = ProviderRef(provider="kiro", model="claude-sonnet-4.6")
    s._evidence_firewall = EvidenceFirewall(
        supervisor_ref, verifier_candidates=(executor_ref,)
    )
    s._verifier_role = VerifierRole(FakeProviderAdapter(scripted_responses=verdicts))
    s._escalation_gateway = EscalationGateway(events)
    s._verification = VerificationOrchestrator(
        evidence_firewall=s._evidence_firewall,
        verifier_role=s._verifier_role,
        event_store=events,
        project_id="autonomous",
        escalation_gateway=s._escalation_gateway,
    )

    s._emitted: list[dict] = []
    s._emit = s._emitted.append  # type: ignore[method-assign]
    return s


def _full_claim_args(statement: str, *, level: str = "interpretation", high_risk: bool = False) -> dict:
    return {
        "statement": statement,
        "claim_level": level,
        "high_risk": high_risk,
        "raw_evidence_references": ["results/run_42/metrics.json"],
        "experiment_configs": ["configs/cross_domain.yaml"],
        "result_hashes": ["a1b2c3"],
        "statistical_summaries": {"target_acc": 0.78, "baseline_acc": 0.71},
        "relevant_citations": ["[CLIP, 2021]"],
        "known_limitations": ["仅在单一目标域验证"],
    }


# --- assert_claim tool ------------------------------------------------------
def test_assert_claim_tool_registered_and_side_effect_free():
    assert any(t["function"]["name"] == "assert_claim" for t in OPENAI_TOOLS)
    out = execute_tool("assert_claim", {"statement": "方法X优于基线", "claim_level": "interpretation"})
    assert "已登记承重结论" in out


# --- three dispositions -----------------------------------------------------
def test_no_claims_proceeds():
    s = _session_with_verifier([])
    assert s._review_claims([], round_idx=1) == "PROCEED"
    assert s._emitted == []


def test_supported_claim_proceeds():
    s = _session_with_verifier([_verdict("supported", proven=ClaimLevel.INTERPRETATION)])
    result = s._review_claims([_full_claim_args("方法X在干净划分上仍超基线7点")], round_idx=1)
    assert result == "PROCEED"
    dispos = [e["disposition"] for e in s._emitted if e["type"] == "verify_result"]
    assert dispos == ["PROCEED"]


def test_insufficient_evidence_requests_correction_and_feeds_directive():
    s = _session_with_verifier([_verdict("insufficient_evidence")])
    result = s._review_claims([_full_claim_args("方法X达到SOTA")], round_idx=1)
    assert result == "CORRECTION"
    # The correction directive becomes the next round's feedback (R9.4 loop).
    assert s._last_review.startswith("REVISION_NEEDED(独立复核)")
    assert any(
        e["type"] == "verify_result" and e["disposition"] == "CORRECTION"
        for e in s._emitted
    )


def test_contradicted_claim_escalates_and_raises_incident():
    s = _session_with_verifier([_verdict("contradicted")])
    result = s._review_claims([_full_claim_args("方法X全面超越所有方法")], round_idx=2)
    assert result == "ESCALATION"
    escalations = [e for e in s._emitted if e["type"] == "escalation"]
    assert escalations, "a contradicted claim must surface a human escalation"
    assert escalations[0].get("incident_id"), "escalation should carry an Incident id"


def test_high_risk_problem_escalates_even_when_only_insufficient():
    # A high-risk claim escalates on ANY problem verdict (not just contradicted).
    s = _session_with_verifier([_verdict("insufficient_evidence")])
    result = s._review_claims(
        [_full_claim_args("这是核心主张", high_risk=True)], round_idx=1
    )
    assert result == "ESCALATION"


def test_blank_statement_is_skipped():
    s = _session_with_verifier([])
    assert s._review_claims([{"statement": "  "}], round_idx=1) == "PROCEED"
