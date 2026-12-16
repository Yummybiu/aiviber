"""Unit tests for the Supervisor role wrapper (spec task 12.3).

Covers structured Supervisor_Decision production with the three-way triage
(R7.1/R7.2/R7.3/R7.4), rejection of malformed decisions (R7.6), and
deterministic claim_policy-based Hallucination_Flag generation (R2.5 / R10.1).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.cognitive_plane import (
    ClaimAssessment,
    RoleOutputError,
    SupervisorRole,
)
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    DecisionRequest,
    Option,
    Project,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    Triage,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
from dual_ai_orchestrator.providers.interface import Role

_NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _project() -> Project:
    return Project(
        project_id="p1",
        goal="g",
        field="f",
        artifact_type="paper_draft",
        executor_provider=ProviderRef(provider="openai", model="gpt-4o"),
        supervisor_provider=ProviderRef(provider="anthropic", model="claude-3-opus"),
    )


def _constitution(
    *, max_level: ClaimLevel = ClaimLevel.MECHANISM_HYPOTHESIS, require_evidence: bool = True
) -> ProjectConstitution:
    return ProjectConstitution(
        version=2,
        identity="researcher",
        central_question="q",
        primary_claim="c",
        publication_target="venue",
        ethics_policy="ethics",
        claim_policy=ClaimPolicy(
            max_claim_level=max_level, require_evidence_for_proven=require_evidence
        ),
        priority=["p"],
        resource_constraints=ResourceConstraint(),
    )


def _decision_request() -> DecisionRequest:
    return DecisionRequest(
        current_objective="obj",
        completed="done",
        decision_to_make="choose",
        options=[Option(option_id="A", description="A")],
        evidence_per_option={"A": "e"},
        cost_and_duration="1h",
        reversibility="reversible",
        main_uncertainty="u",
        recommended_choice="A",
        if_postponed="stalls",
    )


_FULL_DECISION = {
    "decision": "go with A",
    "why": "cheap and reversible",
    "missing_evidence": "",
    "required_validation": "sanity check",
    "allowed_actions": ["run A"],
    "forbidden_shortcuts": ["skip review"],
    "confidence": 0.8,
    "escalate_to_human": False,
    "triage": "AUTO_DECIDE",
}


def _adapter(payload: dict) -> FakeProviderAdapter:
    return FakeProviderAdapter(scripted_responses=[json.dumps(payload)])


# ---------------------------------------------------------------------------
# decide: structured decision + triage (R7.1 / R7.2)
# ---------------------------------------------------------------------------


def test_decide_produces_structured_decision_auto_decide():
    adapter = _adapter(_FULL_DECISION)
    sd = SupervisorRole(adapter).decide(_decision_request(), _project(), _constitution())
    assert sd.triage is Triage.AUTO_DECIDE
    assert sd.decision == "go with A"
    assert adapter.calls[0]["role"] is Role.SUPERVISOR


def test_decide_produces_request_evidence_triage():
    payload = {**_FULL_DECISION, "triage": "REQUEST_EVIDENCE", "missing_evidence": "need baseline"}
    sd = SupervisorRole(_adapter(payload)).decide(
        _decision_request(), _project(), _constitution()
    )
    assert sd.triage is Triage.REQUEST_EVIDENCE
    assert sd.missing_evidence == "need baseline"


def test_decide_rejects_decision_missing_required_field():
    incomplete = {k: v for k, v in _FULL_DECISION.items() if k != "confidence"}
    with pytest.raises(RoleOutputError):
        SupervisorRole(_adapter(incomplete)).decide(
            _decision_request(), _project(), _constitution()
        )


def test_decide_rejects_invalid_triage_value():
    bad = {**_FULL_DECISION, "triage": "MAYBE"}
    with pytest.raises(RoleOutputError):
        SupervisorRole(_adapter(bad)).decide(_decision_request(), _project(), _constitution())


# ---------------------------------------------------------------------------
# assess_output: model-supplied claim assessments
# ---------------------------------------------------------------------------


def test_assess_output_parses_assessments():
    payload = {
        "assessments": [
            {
                "content_ref": "para-3",
                "claimed_level": "proven_conclusion",
                "evidence_backed": False,
            }
        ]
    }
    out = SupervisorRole(_adapter(payload)).assess_output("text", _project(), _constitution())
    assert len(out) == 1
    assert out[0].content_ref == "para-3"


def test_assess_output_rejects_non_list():
    with pytest.raises(RoleOutputError):
        SupervisorRole(_adapter({"assessments": "nope"})).assess_output(
            "text", _project(), _constitution()
        )


# ---------------------------------------------------------------------------
# flag_hallucinations: deterministic claim_policy enforcement (R2.5 / R10.1)
# ---------------------------------------------------------------------------


def test_flag_proven_conclusion_without_evidence():
    role = SupervisorRole(_adapter(_FULL_DECISION))
    assessments = [
        ClaimAssessment(
            content_ref="c1",
            claimed_level=ClaimLevel.PROVEN_CONCLUSION,
            evidence_backed=False,
        )
    ]
    flags = role.flag_hallucinations(assessments, _constitution(max_level=ClaimLevel.PROVEN_CONCLUSION), now=_NOW)
    assert len(flags) == 1
    assert "without supporting evidence" in flags[0].violated_constraint_or_source
    assert flags[0].flagged_content_ref == "c1"


def test_flag_claim_exceeding_policy_max():
    role = SupervisorRole(_adapter(_FULL_DECISION))
    assessments = [
        ClaimAssessment(
            content_ref="c2",
            claimed_level=ClaimLevel.PROVEN_CONCLUSION,
            evidence_backed=True,
        )
    ]
    # policy caps at mechanism_hypothesis -> proven_conclusion exceeds it.
    flags = role.flag_hallucinations(assessments, _constitution(max_level=ClaimLevel.MECHANISM_HYPOTHESIS), now=_NOW)
    assert len(flags) == 1
    assert "exceeds policy max" in flags[0].violated_constraint_or_source


def test_flag_contradicts_source():
    role = SupervisorRole(_adapter(_FULL_DECISION))
    assessments = [
        ClaimAssessment(
            content_ref="c3",
            claimed_level=ClaimLevel.OBSERVATION,
            evidence_backed=True,
            contradicts_source=True,
            source_or_constraint="doi:10.1/xyz",
        )
    ]
    flags = role.flag_hallucinations(assessments, _constitution(), now=_NOW)
    assert len(flags) == 1
    assert "contradicts a cited source" in flags[0].violated_constraint_or_source
    assert "doi:10.1/xyz" in flags[0].violated_constraint_or_source


def test_no_flag_for_policy_compliant_claim():
    role = SupervisorRole(_adapter(_FULL_DECISION))
    assessments = [
        ClaimAssessment(
            content_ref="ok",
            claimed_level=ClaimLevel.INTERPRETATION,
            evidence_backed=True,
        )
    ]
    flags = role.flag_hallucinations(assessments, _constitution(), now=_NOW)
    assert flags == []


def test_proven_conclusion_with_evidence_not_flagged_when_allowed():
    role = SupervisorRole(_adapter(_FULL_DECISION))
    assessments = [
        ClaimAssessment(
            content_ref="ok2",
            claimed_level=ClaimLevel.PROVEN_CONCLUSION,
            evidence_backed=True,
        )
    ]
    flags = role.flag_hallucinations(
        assessments, _constitution(max_level=ClaimLevel.PROVEN_CONCLUSION), now=_NOW
    )
    assert flags == []
