"""Property 32 - evidence firewall: a critical claim lacking an evidence
reference can never become verified, and the Verifier_Package never contains
narrative (spec task 13.2).

# Feature: dual-ai-research-orchestrator, Property 32

**Validates: Requirements 30.1, 30.2, 30.6, 9.5**

Two facets of the same firewall invariant:

* **Package projection (R30.1 / R30.2 / R30.6).** ``build_verifier_package``
  copies only the whitelist fields and drops every narrative field; when any
  whitelist field is missing the firewall refuses to start the review and adopts
  no Verdict (raising ``EvidenceFirewallError``).
* **Claim-strength gate (R9.5).** A critical claim asserted as
  ``proven_conclusion`` whose evidence is not sufficient (no
  ``raw_evidence_references`` / ``result_hashes`` support -> Verifier not
  ``supported``) and which no Human approved can never be admitted as a proven
  conclusion.

The AI's semantic judgement is replaced by a deterministic stub (verdict derived
from whether evidence references exist), so the property isolates the
deterministic firewall / claim-guard invariants.
"""

from __future__ import annotations

from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.cognitive_plane import (
    VERIFIER_PACKAGE_WHITELIST_FIELDS,
    ClaimGuard,
    ClaimRisk,
    ClaimUnderReview,
    EvidenceFirewall,
    EvidenceFirewallError,
    NARRATIVE_BLOCKLIST_FIELDS,
)
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
)

_NOW = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
_SUPERVISOR = ProviderRef(provider="openai", model="gpt-4o")
_EVIDENCE_SOURCED = sorted(
    VERIFIER_PACKAGE_WHITELIST_FIELDS
    - {"constitution_version", "claim_under_review", "claim_level"}
)

_str = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_/", min_size=1, max_size=16)
_str_list = st.lists(_str, min_size=0, max_size=4)


def _constitution(version: int = 3) -> ProjectConstitution:
    return ProjectConstitution(
        version=version,
        identity="SAM2 memory failure diagnosis",
        central_question="why does SAM2 lose memory?",
        primary_claim="memory decay is caused by X",
        publication_target="CVPR 2026",
        ethics_policy="no fabrication",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.PROVEN_CONCLUSION),
        priority=["correctness"],
        resource_constraints=ResourceConstraint(),
    )


def _evidence_with_narrative(**whitelist) -> dict:
    base = dict(whitelist)
    for name in list(NARRATIVE_BLOCKLIST_FIELDS):
        base[name] = f"narrative blob for {name}"
    return base


# ---------------------------------------------------------------------------
# Facet 1 - whitelist projection drops narrative; missing field => refuse.
# ---------------------------------------------------------------------------
@settings(max_examples=100)
@given(
    raw_evidence_references=_str_list,
    experiment_configs=_str_list,
    result_hashes=_str_list,
    relevant_citations=_str_list,
    known_limitations=_str_list,
    drop_field=st.sampled_from(_EVIDENCE_SOURCED),
)
def test_package_is_whitelist_only_and_refuses_when_missing(
    raw_evidence_references,
    experiment_configs,
    result_hashes,
    relevant_citations,
    known_limitations,
    drop_field,
) -> None:
    firewall = EvidenceFirewall(_SUPERVISOR)
    claim = ClaimUnderReview(
        claim_under_review="memory decays with frame distance",
        claim_level=ClaimLevel.INTERPRETATION,
        risk=ClaimRisk.LOW,
    )
    whitelist = {
        "raw_evidence_references": raw_evidence_references,
        "experiment_configs": experiment_configs,
        "result_hashes": result_hashes,
        "statistical_summaries": {"p_value": 0.01},
        "relevant_citations": relevant_citations,
        "known_limitations": known_limitations,
        "requested_verdict_schema": {"type": "object"},
    }

    # complete source -> package carries ONLY whitelist fields (R30.1 / R30.2).
    pkg = firewall.build_verifier_package(
        claim, _evidence_with_narrative(**whitelist), _constitution()
    )
    dumped = pkg.model_dump()
    assert set(dumped) == VERIFIER_PACKAGE_WHITELIST_FIELDS
    for narrative in NARRATIVE_BLOCKLIST_FIELDS:
        assert narrative not in dumped

    # missing a whitelist field -> refuse to start the review, adopt no Verdict
    # (R30.6).
    broken = _evidence_with_narrative(**whitelist)
    del broken[drop_field]
    try:
        firewall.build_verifier_package(claim, broken, _constitution())
    except EvidenceFirewallError as exc:
        assert drop_field in exc.missing_fields
    else:
        raise AssertionError("firewall accepted a package missing a whitelist field")


# ---------------------------------------------------------------------------
# Facet 2 - critical (proven_conclusion) claim without sufficient evidence is
#           never admitted as proven (R9.5).
# ---------------------------------------------------------------------------
@settings(max_examples=100)
@given(
    has_evidence=st.booleans(),
    human_approved=st.booleans(),
    claim_id=_str,
)
def test_critical_claim_without_evidence_never_verified(
    has_evidence, human_approved, claim_id
) -> None:
    guard = ClaimGuard()
    # Deterministic AI-judgement stub: only an evidence-backed claim can earn a
    # "supported" Verifier verdict; an unsupported claim is "insufficient".
    verdict = "supported" if has_evidence else "insufficient_evidence"

    admission = guard.admit_claim(
        claim_id=claim_id,
        asserted_level=ClaimLevel.PROVEN_CONCLUSION,
        verdict=verdict,
        human_approved=human_approved,
    )

    if not has_evidence and not human_approved:
        # R9.5: lacking evidence support and Human approval, it cannot enter as
        # a proven conclusion.
        assert admission.admitted is False
        assert admission.blocked_as_proven is True
    else:
        assert admission.admitted is True
        assert admission.blocked_as_proven is False
