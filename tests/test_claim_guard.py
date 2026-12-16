"""Unit tests for the claim-strength guardrail + Claim_Drift detection.

Spec task 17.3 (Req 9.5 / 10.4). Covers:

* R9.5 - an insufficiently-evidenced claim cannot enter a subsequent Artifact as
  a ``proven_conclusion`` until evidence is brought up or a Human approves it;
* R10.4 - strengthening a claim without new evidence is Claim_Drift and yields a
  :class:`HallucinationFlag`.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.cognitive_plane.claim_guard import (
    EVIDENCE_SUFFICIENT_VERDICTS,
    ClaimGuard,
)
from dual_ai_orchestrator.common.models import ClaimLevel, VerifierVerdict

NOW = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _verdict(value: str) -> VerifierVerdict:
    return VerifierVerdict(
        verdict=value,
        simpler_explanations="x",
        falsification_condition="y",
        proven_claim_level=ClaimLevel.INTERPRETATION,
    )


@pytest.fixture
def guard() -> ClaimGuard:
    return ClaimGuard()


# ---------------------------------------------------------------------------
# R9.5 claim-strength admission gate
# ---------------------------------------------------------------------------


def test_supported_proven_conclusion_is_admitted(guard: ClaimGuard) -> None:
    admission = guard.admit_claim(
        claim_id="c1",
        asserted_level=ClaimLevel.PROVEN_CONCLUSION,
        verdict=_verdict("supported"),
    )
    assert admission.admitted is True
    assert admission.blocked_as_proven is False


@pytest.mark.parametrize(
    "verdict_value",
    ["weakly_supported", "unsupported", "contradicted", "insufficient_evidence"],
)
def test_insufficient_proven_conclusion_is_blocked(
    guard: ClaimGuard, verdict_value: str
) -> None:
    admission = guard.admit_claim(
        claim_id="c1",
        asserted_level=ClaimLevel.PROVEN_CONCLUSION,
        verdict=_verdict(verdict_value),
    )
    assert admission.admitted is False
    assert admission.blocked_as_proven is True
    assert "R9.5" in admission.reason


def test_proven_conclusion_without_verification_is_blocked(guard: ClaimGuard) -> None:
    admission = guard.admit_claim(
        claim_id="c1",
        asserted_level=ClaimLevel.PROVEN_CONCLUSION,
        verdict=None,
    )
    assert admission.admitted is False
    assert admission.blocked_as_proven is True


def test_human_approval_admits_insufficient_proven_conclusion(guard: ClaimGuard) -> None:
    admission = guard.admit_claim(
        claim_id="c1",
        asserted_level=ClaimLevel.PROVEN_CONCLUSION,
        verdict=_verdict("insufficient_evidence"),
        human_approved=True,
    )
    assert admission.admitted is True
    assert admission.blocked_as_proven is False
    assert "Human approval" in admission.reason


@pytest.mark.parametrize(
    "level",
    [
        ClaimLevel.OBSERVATION,
        ClaimLevel.INTERPRETATION,
        ClaimLevel.MECHANISM_HYPOTHESIS,
    ],
)
def test_non_proven_levels_always_admitted(guard: ClaimGuard, level: ClaimLevel) -> None:
    # R9.5 only blocks the "proven_conclusion" form; weaker levels pass even on a
    # poor verdict.
    admission = guard.admit_claim(
        claim_id="c1",
        asserted_level=level,
        verdict=_verdict("insufficient_evidence"),
    )
    assert admission.admitted is True
    assert admission.blocked_as_proven is False


def test_may_enter_as_proven_accepts_raw_string(guard: ClaimGuard) -> None:
    assert guard.may_enter_as_proven("supported") is True
    assert guard.may_enter_as_proven("weakly_supported") is False
    assert guard.may_enter_as_proven(None) is False


def test_evidence_sufficient_verdicts_is_only_supported() -> None:
    assert EVIDENCE_SUFFICIENT_VERDICTS == frozenset({"supported"})


# ---------------------------------------------------------------------------
# R10.4 Claim_Drift detection
# ---------------------------------------------------------------------------


def test_strengthening_without_new_evidence_is_drift(guard: ClaimGuard) -> None:
    flag = guard.detect_claim_drift(
        claim_id="c1",
        previous_level=ClaimLevel.INTERPRETATION,
        new_level=ClaimLevel.PROVEN_CONCLUSION,
        new_evidence_added=False,
        now=NOW,
    )
    assert flag is not None
    assert flag.flagged_content_ref == "c1"
    assert "Claim_Drift" in flag.violated_constraint_or_source
    assert flag.created_at == NOW
    assert flag.resolved is False


def test_strengthening_with_new_evidence_is_not_drift(guard: ClaimGuard) -> None:
    flag = guard.detect_claim_drift(
        claim_id="c1",
        previous_level=ClaimLevel.OBSERVATION,
        new_level=ClaimLevel.PROVEN_CONCLUSION,
        new_evidence_added=True,
        now=NOW,
    )
    assert flag is None


def test_same_level_is_not_drift(guard: ClaimGuard) -> None:
    assert (
        guard.detect_claim_drift(
            claim_id="c1",
            previous_level=ClaimLevel.INTERPRETATION,
            new_level=ClaimLevel.INTERPRETATION,
            new_evidence_added=False,
            now=NOW,
        )
        is None
    )


def test_weakening_is_not_drift(guard: ClaimGuard) -> None:
    assert (
        guard.is_claim_drift(
            previous_level=ClaimLevel.PROVEN_CONCLUSION,
            new_level=ClaimLevel.OBSERVATION,
            new_evidence_added=False,
        )
        is False
    )


def test_is_claim_drift_boolean(guard: ClaimGuard) -> None:
    assert guard.is_claim_drift(
        previous_level=ClaimLevel.OBSERVATION,
        new_level=ClaimLevel.MECHANISM_HYPOTHESIS,
        new_evidence_added=False,
    )
    assert not guard.is_claim_drift(
        previous_level=ClaimLevel.OBSERVATION,
        new_level=ClaimLevel.MECHANISM_HYPOTHESIS,
        new_evidence_added=True,
    )
