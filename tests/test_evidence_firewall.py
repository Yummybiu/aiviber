"""Unit tests for the Evidence Firewall (spec task 13.1, Req 30).

Covers the two deterministic responsibilities:

* ``build_verifier_package`` is a strict whitelist projection: it copies only
  the Requirement 30.1 fields, drops every narrative field (Executor reasoning,
  Supervisor persuasion, conversation log, directional language), and refuses
  (raising ``EvidenceFirewallError``) when any whitelist field is missing
  (R30.1 / R30.2 / R30.6);
* the produced object is a ``VerifierPackage`` whose ``extra="forbid"`` provides
  a type-layer guard against narrative leakage (R30.2);
* ``pick_verifier_provider`` forces a high-risk claim onto a Provider that is
  cross-family with the Supervisor, and reuses the default backend for low-risk
  claims (R30.5).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dual_ai_orchestrator.cognitive_plane import (
    EVIDENCE_SOURCED_WHITELIST_FIELDS,
    NARRATIVE_BLOCKLIST_FIELDS,
    VERIFIER_PACKAGE_WHITELIST_FIELDS,
    ClaimRisk,
    ClaimUnderReview,
    EvidenceFirewall,
    EvidenceFirewallError,
    is_cross_family,
    model_family,
)
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    VerifierPackage,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _constitution(version: int = 3) -> ProjectConstitution:
    return ProjectConstitution(
        version=version,
        identity="SAM2 long-video memory failure diagnosis",
        central_question="why does SAM2 lose memory over long videos?",
        primary_claim="memory decay is caused by X",
        publication_target="CVPR 2026",
        ethics_policy="no fabricated results",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.PROVEN_CONCLUSION),
        priority=["correctness"],
        resource_constraints=ResourceConstraint(),
    )


def _full_evidence(**overrides) -> dict:
    """A complete evidence source carrying every evidence-sourced whitelist field
    *plus* a pile of narrative fields the firewall must discard."""
    base = {
        "raw_evidence_references": ["ev://run/1", "ev://run/2"],
        "experiment_configs": ["cfg-a", "cfg-b"],
        "result_hashes": ["h1", "h2"],
        "statistical_summaries": {"p_value": 0.01, "effect_size": 0.8},
        "relevant_citations": ["doi:10.1/abc"],
        "known_limitations": ["small n"],
        "requested_verdict_schema": {"type": "object"},
        # --- narrative fields that MUST be dropped (R30.2) ------------------
        "executor_reasoning": "I really think this is true because ...",
        "supervisor_persuasion": "B was convinced after a long chat",
        "conversation_log": ["A: ...", "B: ...", "A: ..."],
        "directional_language": "obviously this proves the main claim!",
        "recommended_verdict": "supported",
    }
    base.update(overrides)
    return base


def _claim(risk: ClaimRisk = ClaimRisk.LOW) -> ClaimUnderReview:
    return ClaimUnderReview(
        claim_under_review="memory decay correlates with frame distance",
        claim_level=ClaimLevel.INTERPRETATION,
        risk=risk,
    )


_SUPERVISOR = ProviderRef(provider="openai", model="gpt-4o")


def _firewall(**kwargs) -> EvidenceFirewall:
    return EvidenceFirewall(_SUPERVISOR, **kwargs)


# ---------------------------------------------------------------------------
# Whitelist field-set sanity (R30.1)
# ---------------------------------------------------------------------------


def test_whitelist_matches_verifier_package_model():
    assert VERIFIER_PACKAGE_WHITELIST_FIELDS == frozenset(VerifierPackage.model_fields)
    # evidence-sourced subset excludes the three non-evidence fields.
    assert EVIDENCE_SOURCED_WHITELIST_FIELDS == VERIFIER_PACKAGE_WHITELIST_FIELDS - {
        "constitution_version",
        "claim_under_review",
        "claim_level",
    }


# ---------------------------------------------------------------------------
# build_verifier_package - happy path & projection (R30.1 / R30.2)
# ---------------------------------------------------------------------------


def test_build_projects_only_whitelist_fields():
    fw = _firewall()
    pkg = fw.build_verifier_package(_claim(), _full_evidence(), _constitution(version=5))

    assert isinstance(pkg, VerifierPackage)
    assert pkg.constitution_version == 5
    assert pkg.claim_under_review == "memory decay correlates with frame distance"
    assert pkg.claim_level is ClaimLevel.INTERPRETATION
    assert pkg.raw_evidence_references == ["ev://run/1", "ev://run/2"]
    assert pkg.result_hashes == ["h1", "h2"]
    assert pkg.statistical_summaries == {"p_value": 0.01, "effect_size": 0.8}


def test_build_drops_all_narrative_fields():
    """No narrative source key survives into the package (R30.2)."""
    fw = _firewall()
    pkg = fw.build_verifier_package(_claim(), _full_evidence(), _constitution())

    dumped = pkg.model_dump()
    assert set(dumped) == VERIFIER_PACKAGE_WHITELIST_FIELDS
    for narrative in NARRATIVE_BLOCKLIST_FIELDS:
        assert narrative not in dumped
    # explicit: the persuasive content is nowhere in the serialized package.
    assert "convinced" not in str(dumped).lower()
    assert "obviously" not in str(dumped).lower()


def test_build_ignores_extra_unknown_keys():
    """An arbitrary unexpected key is silently dropped, not an error."""
    fw = _firewall()
    evidence = _full_evidence(some_future_telemetry={"x": 1}, mood="confident")
    pkg = fw.build_verifier_package(_claim(), evidence, _constitution())
    assert "some_future_telemetry" not in pkg.model_dump()
    assert "mood" not in pkg.model_dump()


# ---------------------------------------------------------------------------
# build_verifier_package - missing whitelist field => refuse (R30.6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing_field", sorted(EVIDENCE_SOURCED_WHITELIST_FIELDS))
def test_build_refuses_when_a_whitelist_field_missing(missing_field):
    fw = _firewall()
    evidence = _full_evidence()
    del evidence[missing_field]

    with pytest.raises(EvidenceFirewallError) as excinfo:
        fw.build_verifier_package(_claim(), evidence, _constitution())

    assert missing_field in excinfo.value.missing_fields


def test_build_reports_all_missing_fields():
    fw = _firewall()
    evidence = _full_evidence()
    del evidence["result_hashes"]
    del evidence["relevant_citations"]

    with pytest.raises(EvidenceFirewallError) as excinfo:
        fw.build_verifier_package(_claim(), evidence, _constitution())

    assert set(excinfo.value.missing_fields) == {"result_hashes", "relevant_citations"}


def test_build_refuses_non_mapping_evidence():
    fw = _firewall()
    with pytest.raises(EvidenceFirewallError):
        fw.build_verifier_package(_claim(), ["not", "a", "mapping"], _constitution())  # type: ignore[arg-type]


def test_build_refuses_malformed_value():
    """A malformed whitelist value (empty claim) fails the package contract."""
    fw = _firewall()
    bad_claim = ClaimUnderReview.model_construct(
        claim_under_review="",  # violates min_length=1
        claim_level=ClaimLevel.OBSERVATION,
        risk=ClaimRisk.LOW,
    )
    with pytest.raises(EvidenceFirewallError):
        fw.build_verifier_package(bad_claim, _full_evidence(), _constitution())


# ---------------------------------------------------------------------------
# Type-layer guard: VerifierPackage itself rejects narrative (R30.2)
# ---------------------------------------------------------------------------


def test_verifier_package_forbids_extra_narrative_fields():
    """extra='forbid' rejects any narrative field at the type layer."""
    valid = {
        "constitution_version": 1,
        "claim_under_review": "c",
        "claim_level": ClaimLevel.OBSERVATION,
        "raw_evidence_references": [],
        "experiment_configs": [],
        "result_hashes": [],
        "statistical_summaries": {},
        "relevant_citations": [],
        "known_limitations": [],
        "requested_verdict_schema": {},
    }
    # baseline constructs fine
    VerifierPackage(**valid)
    # adding a narrative field is rejected by the type layer
    with pytest.raises(ValidationError):
        VerifierPackage(**valid, executor_reasoning="leak attempt")


def test_verifier_package_is_frozen():
    pkg = _firewall().build_verifier_package(_claim(), _full_evidence(), _constitution())
    with pytest.raises(ValidationError):
        pkg.claim_under_review = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# pick_verifier_provider - cross-model-family (R30.5)
# ---------------------------------------------------------------------------


def test_low_risk_uses_default_verifier_provider():
    fw = _firewall()  # no explicit default -> supervisor backend (R1.9)
    assert fw.pick_verifier_provider(ClaimRisk.LOW) == _SUPERVISOR

    explicit_default = ProviderRef(provider="kiro", model="kiro-cli")
    fw2 = _firewall(default_verifier_provider=explicit_default)
    assert fw2.pick_verifier_provider(ClaimRisk.LOW) == explicit_default


def test_high_risk_picks_first_cross_family_candidate():
    # first candidate shares provider AND family with the supervisor -> skipped;
    # second candidate is a different provider -> chosen.
    same_family = ProviderRef(provider="openai", model="gpt-4o-mini")
    cross = ProviderRef(provider="anthropic", model="claude-3-opus")
    fw = _firewall(verifier_candidates=(same_family, cross))
    assert fw.pick_verifier_provider(ClaimRisk.HIGH) == cross


def test_high_risk_accepts_same_provider_different_family():
    """Different model family on the same provider still satisfies R30.5."""
    diff_family = ProviderRef(provider="openai", model="o3-pro")
    fw = _firewall(verifier_candidates=(diff_family,))
    assert fw.pick_verifier_provider(ClaimRisk.HIGH) == diff_family


def test_high_risk_refuses_when_no_cross_family_candidate():
    same_family_only = ProviderRef(provider="openai", model="gpt-4-turbo")
    fw = _firewall(verifier_candidates=(same_family_only,))
    with pytest.raises(EvidenceFirewallError):
        fw.pick_verifier_provider(ClaimRisk.HIGH)


def test_high_risk_refuses_with_no_candidates():
    fw = _firewall()
    with pytest.raises(EvidenceFirewallError):
        fw.pick_verifier_provider(ClaimRisk.HIGH)


# ---------------------------------------------------------------------------
# model-family helpers (R30.5)
# ---------------------------------------------------------------------------


def test_model_family_token_extraction():
    assert model_family(ProviderRef(provider="OpenAI", model="gpt-4o")) == ("openai", "gpt")
    assert model_family(ProviderRef(provider="anthropic", model="claude-3-opus")) == (
        "anthropic",
        "claude",
    )


def test_is_cross_family():
    a = ProviderRef(provider="openai", model="gpt-4o")
    same = ProviderRef(provider="openai", model="gpt-4o-mini")
    diff_provider = ProviderRef(provider="anthropic", model="gpt-4o")
    diff_family = ProviderRef(provider="openai", model="o3-mini")

    assert is_cross_family(a, same) is False
    assert is_cross_family(a, diff_provider) is True
    assert is_cross_family(a, diff_family) is True
