"""Property 12 - Verifier input isolation: the review input never contains the
Executor's reasoning narrative (spec task 12.5).

# Feature: dual-ai-research-orchestrator, Property 12

**Validates: Requirements 9.3, 3.5, 3.3**

For any review invocation the Verifier sees ONLY the whitelisted
:class:`VerifierPackage` built by the :class:`EvidenceFirewall` (R30.1 / R9.3):
the prompt context is exactly ``{"verifier_package"}``, no narrative field
(Executor reasoning, Supervisor persuasion, conversation log, directional
language) survives projection (R3.3), and the model is always invoked in a
memoryless ``stateless=True`` session (R3.5).

The Provider is a controllable fake adapter and the verdict it returns is a
deterministic scripted stub, so the property isolates the firewall + role
input-construction invariant.
"""

from __future__ import annotations

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.cognitive_plane import (
    ClaimRisk,
    ClaimUnderReview,
    EvidenceFirewall,
    NARRATIVE_BLOCKLIST_FIELDS,
    VerifierRole,
)
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
from dual_ai_orchestrator.providers.interface import Role

_SUPERVISOR = ProviderRef(provider="openai", model="gpt-4o")

# A unique marker only ever placed inside narrative fields; if it appears in the
# Verifier prompt context, a narrative has leaked.
_NARRATIVE_MARKER = "NARRATIVE_LEAK_MARKER_ZZZ"

_FULL_VERDICT = json.dumps(
    {
        "verdict": "weakly_supported",
        "simpler_explanations": "could be a logging artifact",
        "falsification_condition": "stable memory across 10k frames would falsify it",
        "proven_claim_level": "interpretation",
    }
)

_str = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_/", min_size=1, max_size=16)
_str_list = st.lists(_str, min_size=0, max_size=4)


def _constitution(version: int) -> ProjectConstitution:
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


@settings(max_examples=100)
@given(
    version=st.integers(min_value=1, max_value=50),
    claim_text=_str,
    claim_level=st.sampled_from(list(ClaimLevel)),
    raw_evidence_references=_str_list,
    experiment_configs=_str_list,
    result_hashes=_str_list,
    relevant_citations=_str_list,
    known_limitations=_str_list,
    stat_keys=st.lists(_str, min_size=0, max_size=3, unique=True),
    narrative_count=st.integers(min_value=0, max_value=5),
)
def test_verifier_input_contains_only_whitelisted_package(
    version,
    claim_text,
    claim_level,
    raw_evidence_references,
    experiment_configs,
    result_hashes,
    relevant_citations,
    known_limitations,
    stat_keys,
    narrative_count,
) -> None:
    # --- assemble an evidence source carrying every whitelist field PLUS a pile
    #     of narrative fields the firewall must discard.
    evidence = {
        "raw_evidence_references": raw_evidence_references,
        "experiment_configs": experiment_configs,
        "result_hashes": result_hashes,
        # Exclude keys that collide with a narrative blocklist field name: a stat
        # key literally named "conversation_log" is a pathological input, not the
        # narrative-leak this property guards against (the marker assertion below
        # is the load-bearing isolation check). Such a coincidental substring in a
        # legitimately-whitelisted field must not be mistaken for a leak.
        "statistical_summaries": {
            k: 0.5 for k in stat_keys if k not in NARRATIVE_BLOCKLIST_FIELDS
        },
        "relevant_citations": relevant_citations,
        "known_limitations": known_limitations,
        "requested_verdict_schema": {"type": "object"},
    }
    # Inject narrative fields (named from the blocklist + free-form) carrying the
    # leak marker. None of these may reach the Verifier (R3.3 / R30.2).
    for name in list(NARRATIVE_BLOCKLIST_FIELDS):
        evidence[name] = f"{_NARRATIVE_MARKER} ({name})"
    for i in range(narrative_count):
        evidence[f"extra_narrative_{i}"] = f"{_NARRATIVE_MARKER} extra {i}"

    firewall = EvidenceFirewall(_SUPERVISOR)
    package = firewall.build_verifier_package(
        ClaimUnderReview(
            claim_under_review=claim_text, claim_level=claim_level, risk=ClaimRisk.LOW
        ),
        evidence,
        _constitution(version),
    )

    adapter = FakeProviderAdapter(scripted_responses=[_FULL_VERDICT])
    VerifierRole(adapter).verify(package)

    call = adapter.calls[0]
    # R3.5: memoryless session, routed to the Verifier role.
    assert call["role"] is Role.VERIFIER
    assert call["stateless"] is True

    # R9.3 / R30.1: the prompt context is exactly the whitelisted package.
    prompt = call["prompt"]
    assert set(prompt.context) == {"verifier_package"}

    # R3.3: no narrative survived projection. The load-bearing isolation check is
    # that the unique marker - placed ONLY inside narrative values - is nowhere in
    # the serialized prompt context (no narrative *value* leaked).
    serialized = json.dumps(prompt.context, default=str)
    assert _NARRATIVE_MARKER not in serialized
    # No narrative field NAME became a field of the projected package: the package
    # is a VerifierPackage whose keys are exactly the R30.1 whitelist (extra
    # forbidden), so a blocklist name can never be a top-level package field.
    # (A blocklist name appearing as *user content* of a whitelisted field - e.g.
    # a citation string "narrative" - is legitimate and not a leak, so we check
    # field names, not arbitrary substrings.)
    package_fields = set(package.model_dump().keys())
    for narrative in NARRATIVE_BLOCKLIST_FIELDS:
        assert narrative not in package_fields
