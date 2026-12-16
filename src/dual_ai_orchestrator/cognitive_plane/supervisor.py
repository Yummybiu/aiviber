"""Supervisor role wrapper + structured decision (spec task 12.3).

The Supervisor (role B) is a synthetic Principal Investigator. For every
Decision_Request it emits a structured :class:`SupervisorDecision` whose
``triage`` is exactly one of AUTO_DECIDE / REQUEST_EVIDENCE / ESCALATE_HUMAN
(R7.1 / R7.2). This wrapper drives the model through the :class:`ProviderAdapter`
abstraction and **deterministically** parses the completion into the structured
type - Pydantic enforces every R7.1 fixed field is present, so a malformed
decision is rejected (:class:`RoleOutputError`) rather than consumed downstream.

The triage produced here is the *AI suggestion* layer (R7.3 AUTO_DECIDE for
low-risk/reversible/off-main-line decisions; R7.4 REQUEST_EVIDENCE when evidence
is insufficient). The deterministic *hard guardrail* that can override the AI
suggestion (forcing ESCALATE_HUMAN) lives in the Triage double-adjudication
(spec task 15, ``resolve_triage`` + ``PermissionGate``); this module is the
cognitive-plane half that produces the suggestion.

It also performs **deterministic claim-policy enforcement** (R2.5 / R10.1):
:meth:`SupervisorRole.flag_hallucinations` turns per-statement claim assessments
into :class:`HallucinationFlag` objects whenever a claim exceeds the
constitution's ``claim_policy`` (e.g. a ``proven_conclusion`` without supporting
evidence, or a claim above ``max_claim_level``) or contradicts a cited source.
The *semantic* judgment of which statements are claims (and whether they are
evidence-backed / contradict a source) comes from the model via
:meth:`assess_output`; the policy verdict on those assessments is deterministic.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dual_ai_orchestrator.cognitive_plane.roles import (
    RoleOutputError,
    build_supervisor_prompt,
    parse_json_object,
)
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    DecisionRequest,
    HallucinationFlag,
    Project,
    ProjectConstitution,
    SupervisorDecision,
)
from dual_ai_orchestrator.providers.interface import ProviderAdapter, Role

__all__ = [
    "ClaimAssessment",
    "SupervisorRole",
    "CLAIM_LEVEL_RANK",
]

#: Ordinal strength of each claim level, for deterministic claim_policy checks.
CLAIM_LEVEL_RANK: dict[ClaimLevel, int] = {
    ClaimLevel.OBSERVATION: 0,
    ClaimLevel.INTERPRETATION: 1,
    ClaimLevel.MECHANISM_HYPOTHESIS: 2,
    ClaimLevel.PROVEN_CONCLUSION: 3,
}


class ClaimAssessment(BaseModel):
    """A single per-statement assessment of an Executor claim.

    The model supplies these (semantic judgment of *which* statements are claims,
    their asserted strength, whether they are evidence-backed and whether they
    contradict a cited source); :meth:`SupervisorRole.flag_hallucinations` then
    applies the constitution's claim_policy to them deterministically.
    """

    model_config = ConfigDict(frozen=True)

    content_ref: str = Field(min_length=1)
    claimed_level: ClaimLevel
    evidence_backed: bool = False
    contradicts_source: bool = False
    source_or_constraint: str = ""


class SupervisorRole:
    """Wraps a Provider as the Supervisor role."""

    def __init__(self, adapter: ProviderAdapter) -> None:
        self._adapter = adapter

    # -- R7.1 / R7.2: structured decision ------------------------------------
    def decide(
        self,
        decision_request: DecisionRequest,
        project: Project,
        constitution: ProjectConstitution,
    ) -> SupervisorDecision:
        """Produce a structured Supervisor_Decision for a Decision_Request.

        The Orchestrator is given the full Project context, the constitution and
        the triggering Decision_Request (R3.4). The completion is parsed into a
        :class:`SupervisorDecision`; Pydantic enforces all R7.1 fixed fields and
        a ``triage`` that is exactly one of the three classes (R7.2).

        Raises
        ------
        RoleOutputError
            If the model output is missing a required field or is otherwise
            malformed - the decision is then rejected, not consumed (R7.6).
        """
        prompt = build_supervisor_prompt(decision_request, project, constitution)
        completion = self._adapter.invoke(Role.SUPERVISOR, prompt)
        data = parse_json_object(completion.text)
        try:
            return SupervisorDecision(**data)
        except ValidationError as exc:
            raise RoleOutputError(
                f"incomplete/malformed Supervisor_Decision: {exc}"
            ) from exc

    # -- R2.5 / R10.1: claim assessment via the model ------------------------
    def assess_output(
        self,
        executor_output_text: str,
        project: Project,
        constitution: ProjectConstitution,
    ) -> list[ClaimAssessment]:
        """Ask the model to assess the Executor's output into claim assessments.

        Returns the parsed list of :class:`ClaimAssessment`. The deterministic
        policy verdict is applied separately in :meth:`flag_hallucinations`.

        Raises
        ------
        RoleOutputError
            If the model output is not a JSON object with an ``assessments`` list
            of well-formed entries.
        """
        prompt = build_supervisor_prompt(
            _wrap_text_as_decision_request(executor_output_text), project, constitution
        )
        completion = self._adapter.invoke(Role.SUPERVISOR, prompt)
        data = parse_json_object(completion.text)
        raw = data.get("assessments")
        if not isinstance(raw, list):
            raise RoleOutputError(
                "supervisor assessment output must contain an 'assessments' list"
            )
        assessments: list[ClaimAssessment] = []
        for entry in raw:
            if not isinstance(entry, dict):
                raise RoleOutputError("each claim assessment must be a JSON object")
            try:
                assessments.append(ClaimAssessment(**entry))
            except ValidationError as exc:
                raise RoleOutputError(f"malformed claim assessment: {exc}") from exc
        return assessments

    # -- R2.5 / R10.1: deterministic claim_policy enforcement ----------------
    def flag_hallucinations(
        self,
        assessments: list[ClaimAssessment],
        constitution: ProjectConstitution,
        *,
        now: datetime,
        flag_id_prefix: str = "hf",
    ) -> list[HallucinationFlag]:
        """Deterministically flag claims that violate the claim_policy (R2.5/R10.1).

        A :class:`HallucinationFlag` is produced for an assessment when, per the
        constitution's ``claim_policy``:

        * its claimed level exceeds ``max_claim_level``; or
        * it is a ``proven_conclusion`` while ``require_evidence_for_proven`` and
          it is not evidence-backed; or
        * it contradicts a cited source (model-detected, R10.1).

        The flag records the flagged content reference and the specific violated
        constraint / source. This is pure and deterministic.
        """
        policy = constitution.claim_policy
        max_rank = CLAIM_LEVEL_RANK[policy.max_claim_level]
        flags: list[HallucinationFlag] = []

        for index, assessment in enumerate(assessments):
            violations: list[str] = []

            if CLAIM_LEVEL_RANK[assessment.claimed_level] > max_rank:
                violations.append(
                    f"claim_level '{assessment.claimed_level.value}' exceeds "
                    f"policy max '{policy.max_claim_level.value}'"
                )
            if (
                assessment.claimed_level is ClaimLevel.PROVEN_CONCLUSION
                and policy.require_evidence_for_proven
                and not assessment.evidence_backed
            ):
                violations.append(
                    "stated as proven_conclusion without supporting evidence"
                )
            if assessment.contradicts_source:
                violations.append("contradicts a cited source")

            if not violations:
                continue

            detail = "; ".join(violations)
            if assessment.source_or_constraint:
                detail = f"{detail} [source/constraint: {assessment.source_or_constraint}]"
            flags.append(
                HallucinationFlag(
                    flag_id=f"{flag_id_prefix}-{index}",
                    flagged_content_ref=assessment.content_ref,
                    violated_constraint_or_source=detail,
                    created_at=now,
                )
            )
        return flags


def _wrap_text_as_decision_request(text: str) -> DecisionRequest:
    """Minimal valid Decision_Request wrapper so the supervisor prompt can carry
    the Executor output text for claim assessment.

    This keeps :meth:`SupervisorRole.assess_output` reusing the same prompt
    builder / context-injection path without introducing a separate template.
    """
    snippet = text if text.strip() else "(empty output)"
    return DecisionRequest(
        current_objective="assess executor output for claim-policy violations",
        completed=snippet,
        decision_to_make="which statements violate the claim_policy or sources",
        options=[],
        evidence_per_option={},
        cost_and_duration="",
        reversibility="",
        main_uncertainty="",
        recommended_choice="",
        if_postponed="",
    )
