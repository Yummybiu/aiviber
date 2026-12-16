"""Evidence Firewall - Verifier_Package whitelist projection (spec task 13.1, Req 30).

This module is **pure deterministic cognitive-plane glue**. It performs no AI
calls, imports no Provider SDK and makes no semantic judgement. Its sole job is
to enforce the *evidence firewall* core invariant: when the Orchestrator asks a
Verifier to review a claim, the Verifier must see **only** a structured,
whitelisted :class:`~dual_ai_orchestrator.common.models.VerifierPackage` - never
the Executor's full reasoning, the Supervisor's "being persuaded" process, the
verbose conversation log, or any directional / persuasive language (R30.1 /
R30.2). This realises design.md "子系统 6：证据防火墙（Req 30）".

Two responsibilities (mirroring the design sketch):

* :meth:`EvidenceFirewall.build_verifier_package` - a strict **whitelist
  projection**. It copies *only* the fields enumerated in Requirement 30.1 from
  the source claim / evidence / constitution, discarding everything else. The
  resulting object is a :class:`VerifierPackage`, whose
  ``ConfigDict(frozen=True, extra="forbid")`` provides a **type-layer** second
  line of defence: even if a narrative field somehow reached the constructor it
  would be rejected outright (R30.2). If any whitelist field is missing the
  firewall **refuses to start the review**, demands the package be rebuilt and
  adopts no Verdict (R30.6) by raising :class:`EvidenceFirewallError`.

* :meth:`EvidenceFirewall.pick_verifier_provider` - for a **high-risk** claim the
  Verifier is forced onto a Provider that differs from the Supervisor, or at
  least a different model family (R30.5). The selection is deterministic: the
  first configured candidate that is cross-family with the Supervisor wins; if
  none exists the firewall refuses (cannot satisfy the cross-family invariant).

No state is persisted here; the firewall is a stateless deterministic helper.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ProjectConstitution,
    ProviderRef,
    VerifierPackage,
)

__all__ = [
    "ClaimRisk",
    "ClaimUnderReview",
    "EvidenceFirewallError",
    "EvidenceFirewall",
    "VERIFIER_PACKAGE_WHITELIST_FIELDS",
    "EVIDENCE_SOURCED_WHITELIST_FIELDS",
    "NARRATIVE_BLOCKLIST_FIELDS",
    "model_family",
    "is_cross_family",
]


# ---------------------------------------------------------------------------
# Whitelist / blocklist field sets (R30.1 / R30.2)
# ---------------------------------------------------------------------------

#: The complete Requirement 30.1 whitelist - every field a Verifier_Package may
#: carry. Derived from the model itself so the two can never drift apart.
VERIFIER_PACKAGE_WHITELIST_FIELDS: frozenset[str] = frozenset(VerifierPackage.model_fields)

#: The subset of the whitelist that is projected from the *evidence* source
#: mapping (the remaining three - ``constitution_version`` /
#: ``claim_under_review`` / ``claim_level`` - come from the constitution and the
#: claim object respectively).
EVIDENCE_SOURCED_WHITELIST_FIELDS: frozenset[str] = VERIFIER_PACKAGE_WHITELIST_FIELDS - {
    "constitution_version",
    "claim_under_review",
    "claim_level",
}

#: A *non-exhaustive*, illustrative blocklist of narrative field names the
#: firewall must never let through. The projection drops any key not on the
#: whitelist, so this set is not load-bearing for safety (the whitelist +
#: ``extra="forbid"`` are); it exists to document intent and to give tests
#: concrete adversarial inputs to assert against (R30.2).
NARRATIVE_BLOCKLIST_FIELDS: frozenset[str] = frozenset(
    {
        "executor_reasoning",
        "executor_thought_process",
        "executor_chain_of_thought",
        "supervisor_persuasion",
        "supervisor_was_convinced",
        "conversation_log",
        "dialogue_transcript",
        "directional_language",
        "persuasive_summary",
        "recommended_verdict",  # any nudge toward an answer is directional
        "narrative",
    }
)


class ClaimRisk(str, Enum):
    """Risk tier of a claim under review, governing cross-model-family policy.

    ``HIGH`` claims force the Verifier onto a Provider / model family distinct
    from the Supervisor (R30.5); ``LOW`` claims may reuse the default Verifier
    backend (which per R1.9 may be the Supervisor backend in a memoryless
    session).
    """

    LOW = "low"
    HIGH = "high"


class ClaimUnderReview(BaseModel):
    """Structured, narrative-free description of the claim to be reviewed.

    Deliberately minimal: it carries only the two whitelist fields that
    originate from the claim itself (``claim_under_review`` / ``claim_level``)
    plus its risk tier. There is no field through which Executor reasoning or
    directional language could ride along into the Verifier_Package.
    """

    model_config = ConfigDict(frozen=True)

    claim_under_review: str = Field(min_length=1)
    claim_level: ClaimLevel
    risk: ClaimRisk = ClaimRisk.LOW


class EvidenceFirewallError(Exception):
    """Raised when a Verifier_Package cannot be built safely (R30.6).

    Carries the offending field names so the caller can rebuild the package.
    Per R30.6 the Orchestrator must then refuse to start the review and adopt no
    Verdict.

    Attributes
    ----------
    reason:
        Human-readable explanation.
    missing_fields:
        Whitelist fields that were absent from the source (R30.6).
    forbidden_fields:
        Narrative / non-whitelist fields that were rejected (R30.2). Normally
        empty because projection drops them silently; populated only when the
        type-layer ``extra="forbid"`` guard fires.
    """

    def __init__(
        self,
        reason: str,
        *,
        missing_fields: tuple[str, ...] = (),
        forbidden_fields: tuple[str, ...] = (),
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.missing_fields = missing_fields
        self.forbidden_fields = forbidden_fields


# ---------------------------------------------------------------------------
# Model-family helpers (R30.5)
# ---------------------------------------------------------------------------

_FAMILY_TOKEN_RE = re.compile(r"[a-z]+")


def _family_token(model: str) -> str:
    """Coarse model-family token derived from a model name.

    Takes the first alphabetic run of the lower-cased model string, e.g.
    ``"gpt-4o"`` -> ``"gpt"``, ``"claude-3-opus"`` -> ``"claude"``,
    ``"o3-mini"`` -> ``""`` (falls back to the raw lower-cased string when no
    alphabetic prefix exists). Deterministic and dependency-free.
    """
    lowered = model.strip().lower()
    match = _FAMILY_TOKEN_RE.search(lowered)
    return match.group(0) if match else lowered


def model_family(provider: ProviderRef) -> tuple[str, str]:
    """Return the ``(provider, family_token)`` identity used for R30.5 checks."""
    return (provider.provider.strip().lower(), _family_token(provider.model))


def is_cross_family(a: ProviderRef, b: ProviderRef) -> bool:
    """True iff ``a`` and ``b`` differ by Provider **or** by model family (R30.5).

    The Supervisor / Verifier pairing is acceptable for a high-risk claim when
    this returns ``True``; it is rejected only when both the Provider *and* the
    model family coincide.
    """
    pa, fa = model_family(a)
    pb, fb = model_family(b)
    return pa != pb or fa != fb


# ---------------------------------------------------------------------------
# Evidence Firewall
# ---------------------------------------------------------------------------


class EvidenceFirewall:
    """Deterministic Verifier_Package whitelist projector + cross-family picker.

    Parameters
    ----------
    supervisor_provider:
        The Provider the Supervisor runs on. High-risk Verifier selection must
        be cross-family with this (R30.5).
    verifier_candidates:
        Ordered candidate Providers eligible to host the Verifier for a
        high-risk claim. The first candidate that is cross-family with
        ``supervisor_provider`` is chosen (deterministic).
    default_verifier_provider:
        Provider used for a low-risk claim. Defaults to ``supervisor_provider``
        (R1.9: the Verifier may run on the Supervisor backend in a memoryless
        session when no separate backend is configured).
    """

    def __init__(
        self,
        supervisor_provider: ProviderRef,
        *,
        verifier_candidates: tuple[ProviderRef, ...] = (),
        default_verifier_provider: ProviderRef | None = None,
    ) -> None:
        self._supervisor_provider = supervisor_provider
        self._verifier_candidates = tuple(verifier_candidates)
        self._default_verifier_provider = (
            default_verifier_provider
            if default_verifier_provider is not None
            else supervisor_provider
        )

    # -- R30.1 / R30.2 / R30.6: whitelist projection -------------------------
    def build_verifier_package(
        self,
        claim: ClaimUnderReview,
        evidence: Mapping[str, Any],
        constitution: ProjectConstitution,
    ) -> VerifierPackage:
        """Project a :class:`VerifierPackage` from source material (R30.1/R30.2).

        Only the Requirement 30.1 whitelist fields are copied: the evidence
        mapping contributes :data:`EVIDENCE_SOURCED_WHITELIST_FIELDS`, the claim
        contributes ``claim_under_review`` / ``claim_level`` and the constitution
        contributes ``constitution_version``. Every other key in ``evidence`` -
        including any narrative field such as ``executor_reasoning`` - is
        **dropped** and never reaches the Verifier (R30.2).

        Raises
        ------
        EvidenceFirewallError
            If ``evidence`` is not a mapping, if any whitelist field is missing
            from the source, or if the projected values fail the
            :class:`VerifierPackage` contract (e.g. the ``extra="forbid"``
            type-layer guard fires, or a value is malformed). In every case the
            review must not be started and no Verdict adopted (R30.6).
        """
        if not isinstance(evidence, Mapping):
            raise EvidenceFirewallError(
                "evidence source must be a mapping of whitelist fields",
            )

        # --- strict whitelist projection: copy ONLY evidence-sourced
        #     whitelist keys; everything else (narrative, dialogue, directional
        #     language, ...) is discarded here (R30.2).
        projected: dict[str, Any] = {}
        missing: list[str] = []
        for field in sorted(EVIDENCE_SOURCED_WHITELIST_FIELDS):
            if field not in evidence:
                missing.append(field)
            else:
                projected[field] = evidence[field]

        if missing:
            raise EvidenceFirewallError(
                "Verifier_Package missing whitelist field(s); refusing review "
                "and adopting no Verdict (R30.6)",
                missing_fields=tuple(missing),
            )

        # --- claim- and constitution-sourced whitelist fields.
        projected["claim_under_review"] = claim.claim_under_review
        projected["claim_level"] = claim.claim_level
        projected["constitution_version"] = constitution.version

        # --- type-layer second line of defence (R30.2): VerifierPackage is
        #     frozen + extra="forbid", so any stray narrative key or malformed
        #     value is rejected here rather than silently leaking.
        try:
            return VerifierPackage(**projected)
        except ValidationError as exc:
            forbidden = tuple(
                str(err["loc"][0])
                for err in exc.errors()
                if err.get("type") == "extra_forbidden" and err.get("loc")
            )
            raise EvidenceFirewallError(
                "Verifier_Package failed the whitelist contract; refusing review "
                "and adopting no Verdict (R30.2/R30.6)",
                forbidden_fields=forbidden,
            ) from exc

    # -- R30.5: cross-model-family Verifier selection ------------------------
    def pick_verifier_provider(self, claim_risk: ClaimRisk) -> ProviderRef:
        """Pick the Verifier Provider for a claim of the given risk (R30.5).

        * ``LOW`` -> the configured default Verifier Provider (may equal the
          Supervisor backend per R1.9).
        * ``HIGH`` -> the first configured candidate that is cross-family with
          the Supervisor (different Provider or at least different model
          family). If no such candidate exists the firewall refuses.

        Raises
        ------
        EvidenceFirewallError
            If a high-risk claim has no cross-family candidate available - the
            cross-family invariant cannot be satisfied, so review must not start.
        """
        if claim_risk is ClaimRisk.LOW:
            return self._default_verifier_provider

        for candidate in self._verifier_candidates:
            if is_cross_family(candidate, self._supervisor_provider):
                return candidate

        raise EvidenceFirewallError(
            "high-risk claim requires a Verifier Provider that is cross-family "
            "with the Supervisor, but none is configured (R30.5)",
        )
