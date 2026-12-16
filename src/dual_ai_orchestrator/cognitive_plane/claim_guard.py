"""Claim-strength guardrail + Claim_Drift detection (spec task 17.3, Req 9.5 / 10.4).

This module is **pure deterministic cognitive-plane glue**: it performs no AI
call, imports no Provider SDK and makes no semantic judgement of its own. The
*semantic* inputs - what a claim's asserted strength is, whether a Verifier
judged its evidence sufficient, and whether new evidence was added between
iterations - are supplied by the upstream roles (Supervisor / Verifier). This
module turns those inputs into two deterministic, testable guarantees:

* **Claim-strength guardrail (R9.5).** A claim whose evidence the Verifier judged
  insufficient for its stated strength must **not** enter any subsequent Artifact
  as a ``proven_conclusion`` until either the evidence is brought up (the
  Verifier returns ``supported``) or a Human approves it.
  :meth:`ClaimGuard.admit_claim` is the single admission gate that enforces this.

* **Claim_Drift detection (R10.4).** When a claim is strengthened to a stronger
  assertion level across iterations **without any new supporting evidence**, that
  is Claim_Drift and a :class:`HallucinationFlag` must be raised.
  :meth:`ClaimGuard.detect_claim_drift` performs this deterministic comparison.

The module is intentionally side-effect-free: it returns admission decisions and
unrecorded :class:`HallucinationFlag` objects. Persisting flags to the Run_Log
and the Decision_Ledger and driving their correction lifecycle is the job of the
Hallucination tracker (spec task 17.5); blocking / escalating the stage is the
job of the Verification orchestrator (spec task 17.1). Keeping detection pure
makes both reuse it without coupling to persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from dual_ai_orchestrator.cognitive_plane.supervisor import CLAIM_LEVEL_RANK
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    HallucinationFlag,
    VerifierVerdict,
)

__all__ = [
    "EVIDENCE_SUFFICIENT_VERDICTS",
    "ClaimAdmission",
    "ClaimGuard",
]

#: The set of Verifier_Verdict values that count as "evidence is sufficient for
#: the stated strength" (R9.5). Only an explicit ``supported`` verdict clears a
#: claim to enter a subsequent Artifact as a ``proven_conclusion``; every other
#: verdict (``weakly_supported`` / ``unsupported`` / ``contradicted`` /
#: ``insufficient_evidence``) means the evidence is *not* sufficient.
EVIDENCE_SUFFICIENT_VERDICTS: frozenset[str] = frozenset({"supported"})


def _verdict_value(verdict: VerifierVerdict | str | None) -> str | None:
    """Normalise a verdict input to its string value (or ``None``)."""
    if verdict is None:
        return None
    if isinstance(verdict, VerifierVerdict):
        return verdict.verdict
    return str(verdict)


@dataclass(frozen=True)
class ClaimAdmission:
    """Result of the claim-strength admission gate (R9.5).

    Attributes
    ----------
    claim_id:
        Identifier of the claim being admitted into an Artifact.
    asserted_level:
        The strength at which the claim is being asserted.
    admitted:
        ``True`` when the claim may enter the subsequent Artifact at
        ``asserted_level``. ``False`` when it is blocked (R9.5).
    blocked_as_proven:
        ``True`` iff the claim was blocked specifically because it tried to enter
        as ``proven_conclusion`` without sufficient evidence or Human approval.
    reason:
        Human-readable explanation of the decision.
    """

    claim_id: str
    asserted_level: ClaimLevel
    admitted: bool
    blocked_as_proven: bool
    reason: str


class ClaimGuard:
    """Deterministic claim-strength guardrail + Claim_Drift detector (Req 9.5/10.4).

    Stateless: all the information needed for a decision is passed in per call,
    so the same guard instance can be shared freely. The caller owns persistence
    and lifecycle.
    """

    # -- R9.5: claim-strength admission gate --------------------------------
    def may_enter_as_proven(
        self,
        verdict: VerifierVerdict | str | None,
        *,
        human_approved: bool = False,
    ) -> bool:
        """Whether a claim may enter an Artifact as ``proven_conclusion`` (R9.5).

        Allowed only when the evidence is sufficient (the Verifier returned
        ``supported``) **or** a Human has approved it. A missing verdict
        (``None`` - the claim has not been independently verified) never clears
        the bar on its own.
        """
        if human_approved:
            return True
        return _verdict_value(verdict) in EVIDENCE_SUFFICIENT_VERDICTS

    def admit_claim(
        self,
        *,
        claim_id: str,
        asserted_level: ClaimLevel,
        verdict: VerifierVerdict | str | None,
        human_approved: bool = False,
    ) -> ClaimAdmission:
        """Decide whether ``claim_id`` may enter a subsequent Artifact (R9.5).

        The guardrail bites only on ``proven_conclusion``: a claim asserted at any
        weaker level (observation / interpretation / mechanism_hypothesis) is
        always admitted at that level - R9.5 only blocks the "已证结论" form. A
        claim asserted as ``proven_conclusion`` is blocked unless its evidence is
        sufficient (Verifier ``supported``) or a Human approved it; in that case
        it must be downgraded or have its evidence brought up before it can be
        re-admitted as proven.

        This method never silently downgrades the claim - it reports the block so
        the caller (Verification orchestrator, task 17.1) can route a correction
        directive or escalate, and so the claim does not slip into an Artifact as
        a proven conclusion (R9.5).
        """
        if asserted_level is not ClaimLevel.PROVEN_CONCLUSION:
            return ClaimAdmission(
                claim_id=claim_id,
                asserted_level=asserted_level,
                admitted=True,
                blocked_as_proven=False,
                reason=(
                    f"claim asserted at '{asserted_level.value}' (not a proven "
                    "conclusion); admitted"
                ),
            )

        if self.may_enter_as_proven(verdict, human_approved=human_approved):
            cleared_by = (
                "Human approval"
                if human_approved
                else f"Verifier verdict '{_verdict_value(verdict)}'"
            )
            return ClaimAdmission(
                claim_id=claim_id,
                asserted_level=asserted_level,
                admitted=True,
                blocked_as_proven=False,
                reason=f"proven_conclusion cleared by {cleared_by}; admitted",
            )

        verdict_value = _verdict_value(verdict)
        detail = (
            "no independent verification yet"
            if verdict_value is None
            else f"Verifier verdict '{verdict_value}' is not sufficient"
        )
        return ClaimAdmission(
            claim_id=claim_id,
            asserted_level=asserted_level,
            admitted=False,
            blocked_as_proven=True,
            reason=(
                "blocked: a 'proven_conclusion' requires sufficient evidence "
                f"(Verifier 'supported') or Human approval - {detail} (R9.5)"
            ),
        )

    # -- R10.4: Claim_Drift detection ---------------------------------------
    def is_claim_drift(
        self,
        *,
        previous_level: ClaimLevel,
        new_level: ClaimLevel,
        new_evidence_added: bool,
    ) -> bool:
        """Whether strengthening from ``previous_level`` to ``new_level`` drifts.

        Claim_Drift (R10.4) is the strengthening of a claim's asserted level
        *without* any new supporting evidence. Returns ``True`` iff the new level
        is strictly stronger than the previous one and no new evidence was added.
        A claim held at the same level, weakened, or strengthened *with* new
        evidence is not drift.
        """
        strengthened = CLAIM_LEVEL_RANK[new_level] > CLAIM_LEVEL_RANK[previous_level]
        return strengthened and not new_evidence_added

    def detect_claim_drift(
        self,
        *,
        claim_id: str,
        previous_level: ClaimLevel,
        new_level: ClaimLevel,
        new_evidence_added: bool,
        now: datetime,
        flag_id: str | None = None,
    ) -> HallucinationFlag | None:
        """Detect Claim_Drift and build a :class:`HallucinationFlag` if present.

        Returns an *unrecorded* :class:`HallucinationFlag` when the transition is
        Claim_Drift per :meth:`is_claim_drift` (R10.4), or ``None`` otherwise. The
        flag records the drifting claim reference and the specific
        previous→new-level violation; persisting it to the Run_Log /
        Decision_Ledger and driving its correction lifecycle is the Hallucination
        tracker's job (task 17.5).
        """
        if not self.is_claim_drift(
            previous_level=previous_level,
            new_level=new_level,
            new_evidence_added=new_evidence_added,
        ):
            return None

        return HallucinationFlag(
            flag_id=flag_id or f"drift-{claim_id}",
            flagged_content_ref=claim_id,
            violated_constraint_or_source=(
                f"Claim_Drift: strengthened from '{previous_level.value}' to "
                f"'{new_level.value}' without new supporting evidence (R10.4)"
            ),
            created_at=now,
        )
