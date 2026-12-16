"""Unit tests for the Verifier role wrapper (spec task 12.4, Req 9 / Req 30).

Covers input isolation (only a VerifierPackage accepted, no Executor narrative),
the memoryless (stateless) session, and the structured Verifier_Verdict with the
three mandatory answers (R30.3 / R30.4).
"""

from __future__ import annotations

import json

import pytest

from dual_ai_orchestrator.cognitive_plane import (
    RoleOutputError,
    VerifierInputError,
    VerifierRole,
)
from dual_ai_orchestrator.common.models import ClaimLevel, VerifierPackage
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
from dual_ai_orchestrator.providers.interface import Role


def _package() -> VerifierPackage:
    return VerifierPackage(
        constitution_version=4,
        claim_under_review="memory decays with frame distance",
        claim_level=ClaimLevel.INTERPRETATION,
        raw_evidence_references=["ev://1"],
        experiment_configs=["cfg"],
        result_hashes=["h1"],
        statistical_summaries={"p": 0.01},
        relevant_citations=["doi:1"],
        known_limitations=["small n"],
        requested_verdict_schema={"type": "object"},
    )


_FULL_VERDICT = {
    "verdict": "weakly_supported",
    "simpler_explanations": "could be a logging artifact",
    "falsification_condition": "stable memory across 10k frames would falsify it",
    "proven_claim_level": "interpretation",
}


def _adapter(payload: dict) -> FakeProviderAdapter:
    return FakeProviderAdapter(scripted_responses=[json.dumps(payload)])


# ---------------------------------------------------------------------------
# happy path + memoryless session (R3.5 / R9.3 / R30.3 / R30.4)
# ---------------------------------------------------------------------------


def test_verify_returns_structured_verdict():
    adapter = _adapter(_FULL_VERDICT)
    verdict = VerifierRole(adapter).verify(_package())
    assert verdict.verdict == "weakly_supported"
    assert verdict.simpler_explanations
    assert verdict.falsification_condition
    assert verdict.proven_claim_level is ClaimLevel.INTERPRETATION


def test_verify_runs_in_stateless_memoryless_session():
    adapter = _adapter(_FULL_VERDICT)
    VerifierRole(adapter).verify(_package())
    assert adapter.calls[0]["role"] is Role.VERIFIER
    assert adapter.calls[0]["stateless"] is True


def test_verify_prompt_contains_no_narrative():
    adapter = _adapter(_FULL_VERDICT)
    VerifierRole(adapter).verify(_package())
    prompt = adapter.calls[0]["prompt"]
    # only the whitelisted package projection is in context.
    assert set(prompt.context) == {"verifier_package"}
    serialized = json.dumps(prompt.context)
    for narrative in ("executor_reasoning", "conversation_log", "persuasion"):
        assert narrative not in serialized


# ---------------------------------------------------------------------------
# input isolation (R30.1 / R30.2)
# ---------------------------------------------------------------------------


def test_verify_rejects_non_package_input():
    adapter = _adapter(_FULL_VERDICT)
    role = VerifierRole(adapter)
    with pytest.raises(VerifierInputError):
        role.verify({"claim_under_review": "x", "executor_reasoning": "leak"})  # type: ignore[arg-type]
    # no model call made for rejected input.
    assert adapter.call_count == 0


# ---------------------------------------------------------------------------
# mandatory triple enforcement (R30.4) + verdict validation (R30.3)
# ---------------------------------------------------------------------------


def test_verify_rejects_empty_simpler_explanations():
    bad = {**_FULL_VERDICT, "simpler_explanations": "   "}
    with pytest.raises(RoleOutputError):
        VerifierRole(_adapter(bad)).verify(_package())


def test_verify_rejects_empty_falsification_condition():
    bad = {**_FULL_VERDICT, "falsification_condition": ""}
    with pytest.raises(RoleOutputError):
        VerifierRole(_adapter(bad)).verify(_package())


def test_verify_rejects_invalid_verdict_value():
    bad = {**_FULL_VERDICT, "verdict": "definitely_true"}
    with pytest.raises(RoleOutputError):
        VerifierRole(_adapter(bad)).verify(_package())


def test_verify_rejects_missing_field():
    bad = {k: v for k, v in _FULL_VERDICT.items() if k != "proven_claim_level"}
    with pytest.raises(RoleOutputError):
        VerifierRole(_adapter(bad)).verify(_package())
