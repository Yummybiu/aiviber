"""Verifier role wrapper with input isolation (spec task 12.4, Req 9 / Req 30).

The Verifier (role B') is an INDEPENDENT reviewer. This wrapper enforces the
evidence-firewall contract at the role boundary:

* **Input isolation (R3.5 / R9.3 / R30.1 / R30.2).** :meth:`VerifierRole.verify`
  accepts *only* a :class:`VerifierPackage` - the whitelisted structure produced
  by the :class:`EvidenceFirewall` (spec task 13.1). It refuses any other input
  type. Because the package is ``frozen`` + ``extra="forbid"`` it cannot carry
  the Executor's reasoning narrative, the Supervisor's deliberation, conversation
  logs or directional language. The prompt is built from the package alone, so
  no narrative can leak into the review.
* **Memoryless session (R3.5 / R9.3).** The model is always invoked with
  ``stateless=True`` so the review runs in a no-memory session.
* **Seven checks (R9.2).** The seven mandatory checks are surfaced in the prompt
  (see :data:`roles.SEVEN_VERIFIER_CHECKS`).
* **Structured verdict with the mandatory triple (R30.3 / R30.4).** The
  completion is deterministically parsed into a :class:`VerifierVerdict`; its
  verdict is one of the five allowed values, and the three mandatory answers -
  simpler explanations, the falsification condition and the proven claim level -
  are enforced to be substantive (non-empty).

As with the other roles the model's semantic answer is opaque; parsing and
validation are deterministic so tests use scripted fake-adapter completions.
"""

from __future__ import annotations

from pydantic import ValidationError

from dual_ai_orchestrator.cognitive_plane.roles import (
    RoleOutputError,
    build_verifier_prompt,
    parse_json_object,
)
from dual_ai_orchestrator.common.models import VerifierPackage, VerifierVerdict
from dual_ai_orchestrator.providers.interface import ProviderAdapter, Role

__all__ = [
    "VerifierInputError",
    "VerifierRole",
]


class VerifierInputError(Exception):
    """Raised when something other than a :class:`VerifierPackage` is supplied.

    Input isolation is non-negotiable: the Verifier may only ever see a
    whitelisted package (R30.1 / R30.2). Any attempt to pass raw narrative, a
    dict, an Artifact + Executor reasoning, etc., is rejected here.
    """


class VerifierRole:
    """Wraps a Provider as the Verifier role (always memoryless).

    Parameters
    ----------
    adapter:
        The Provider adapter the Verifier runs on. It should be cross-family with
        the Supervisor for high-risk claims (selected upstream by the
        :class:`EvidenceFirewall`, R30.5); this wrapper does not re-decide that.
    """

    def __init__(self, adapter: ProviderAdapter) -> None:
        self._adapter = adapter

    # -- R9.2 / R9.3 / R30.1-R30.4: isolated, memoryless review --------------
    def verify(self, package: VerifierPackage) -> VerifierVerdict:
        """Independently review a claim from ONLY its Verifier_Package.

        Parameters
        ----------
        package:
            The whitelisted :class:`VerifierPackage` built by the
            :class:`EvidenceFirewall`. Must be a ``VerifierPackage`` instance;
            anything else is rejected (input isolation, R30.1 / R30.2).

        Returns
        -------
        VerifierVerdict
            The structured verdict with the mandatory triple (R30.3 / R30.4).

        Raises
        ------
        VerifierInputError
            If ``package`` is not a :class:`VerifierPackage`.
        RoleOutputError
            If the completion is malformed, the verdict value is not one of the
            five allowed values, or any of the three mandatory answers is empty.
        """
        if not isinstance(package, VerifierPackage):
            raise VerifierInputError(
                "Verifier input must be a VerifierPackage built by the "
                "EvidenceFirewall; refusing to review arbitrary input "
                "(input isolation, R30.1/R30.2)"
            )

        prompt = build_verifier_prompt(package)
        # memoryless session (R3.5 / R9.3): always stateless.
        completion = self._adapter.invoke(Role.VERIFIER, prompt, stateless=True)

        data = parse_json_object(completion.text)
        try:
            verdict = VerifierVerdict(**data)
        except ValidationError as exc:
            raise RoleOutputError(
                f"incomplete/malformed Verifier_Verdict: {exc}"
            ) from exc

        # R30.4: the three mandatory answers must be substantive, not empty.
        if not verdict.simpler_explanations.strip():
            raise RoleOutputError(
                "Verifier_Verdict missing mandatory 'simpler_explanations' (R30.4)"
            )
        if not verdict.falsification_condition.strip():
            raise RoleOutputError(
                "Verifier_Verdict missing mandatory 'falsification_condition' (R30.4)"
            )
        # proven_claim_level is a ClaimLevel enum -> always present & valid.
        return verdict
