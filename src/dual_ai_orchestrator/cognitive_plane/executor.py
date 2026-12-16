"""Executor role wrapper (spec task 12.2, Req 3.1 / Req 2.4).

The Executor (role A) advances the Project and, at decision forks, emits a
structured :class:`DecisionRequest` instead of asking the User directly. This
wrapper drives the model through the :class:`ProviderAdapter` abstraction, then
**deterministically** parses and validates the completion into an
:class:`ExecutorOutput`. The AI's semantic content is opaque text; everything
this module does to it is deterministic, so tests can feed scripted completions
through a fake adapter.

Three constraints from the design / requirements are enforced here (R3.1 last
clause: "受沙箱+预算+resource_constraints 约束"):

* **Budget.** An optional ``budget_guard`` callable gates execution *before* the
  model is even invoked; when it reports no budget, :class:`BudgetExhaustedError`
  is raised and no call is made.
* **resource_constraints (R2.4).** When the constitution's resource_constraints
  forbid GPU work, an action that requires the GPU is rejected with
  :class:`ResourceConstraintViolation` - the Executor is confined to non-GPU
  work (literature search, experiment design, code prep, claim audit, outlining).
* **Sandbox.** An optional ``sandbox`` predicate vets each proposed action;
  actions it rejects raise :class:`SandboxViolation`.

The produced output is always bound to the *active* ``constitution_version``
(R2.8), regardless of what the model claims.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dual_ai_orchestrator.cognitive_plane.roles import (
    RoleOutputError,
    build_executor_prompt,
    parse_json_object,
)
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    DecisionRequest,
    Project,
    ProjectConstitution,
)
from dual_ai_orchestrator.providers.interface import Prompt, ProviderAdapter, Role

__all__ = [
    "ExecutorAction",
    "ExecutorClaim",
    "ExecutorOutput",
    "ExecutorConstraintError",
    "BudgetExhaustedError",
    "ResourceConstraintViolation",
    "SandboxViolation",
    "ExecutorRole",
]


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------


class ExecutorAction(BaseModel):
    """A concrete work step the Executor took (non-fork output)."""

    model_config = ConfigDict(frozen=True)

    description: str = Field(min_length=1)
    kind: str = "general"
    requires_gpu: bool = False


class ExecutorClaim(BaseModel):
    """A substantive claim the Executor asserted in this step, for independent review.

    When the Executor's step produces a load-bearing assertion (e.g. "method X
    beats baseline Y", or elevates a phenomenon toward a conclusion), it surfaces
    the claim here so the autonomous driver can route it through the independent,
    memoryless Verifier (B') *before* the step is accepted (防共同幻觉 / claim 漂移,
    R5.5 / R9.1). The claim is narrative-free: ``statement`` is the claim text,
    ``level`` its asserted strength, ``high_risk`` forces a cross-model-family
    Verifier (R30.5), and ``evidence`` carries ONLY the Verifier_Package
    whitelist fields (raw_evidence_references / experiment_configs / result_hashes
    / statistical_summaries / relevant_citations / known_limitations /
    requested_verdict_schema) — anything else is dropped by the Evidence Firewall.

    Optional: when ``None`` the step carries no claim and the Verifier is not
    invoked (backward compatible).
    """

    model_config = ConfigDict(frozen=True)

    statement: str = Field(min_length=1)
    level: ClaimLevel
    high_risk: bool = False
    evidence: dict[str, Any] = Field(default_factory=dict)


class ExecutorOutput(BaseModel):
    """The structured result of one :meth:`ExecutorRole.advance` call.

    Exactly one of ``action`` / ``decision_request`` is populated: at a decision
    fork the Executor emits a Decision_Request (``needs_decision`` is then
    ``True``); otherwise it reports the action it took. ``constitution_version``
    binds the output to the active constitution (R2.8). An optional ``claim`` may
    accompany a non-fork action when the step asserts something load-bearing that
    the independent Verifier should review (R5.5 / R9.1).
    """

    model_config = ConfigDict(frozen=True)

    constitution_version: int = Field(ge=1)
    narrative: str = ""
    action: ExecutorAction | None = None
    decision_request: DecisionRequest | None = None
    claim: ExecutorClaim | None = None

    @property
    def needs_decision(self) -> bool:
        return self.decision_request is not None


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ExecutorConstraintError(Exception):
    """Base class for Executor constraint violations (sandbox/budget/resource)."""


class BudgetExhaustedError(ExecutorConstraintError):
    """Raised when the budget guard denies execution before any model call."""


class ResourceConstraintViolation(ExecutorConstraintError):
    """Raised when a proposed action violates the constitution resource_constraints (R2.4)."""


class SandboxViolation(ExecutorConstraintError):
    """Raised when a proposed action is rejected by the sandbox predicate."""


# ---------------------------------------------------------------------------
# Executor role
# ---------------------------------------------------------------------------


class ExecutorRole:
    """Wraps a Provider as the Executor role.

    Parameters
    ----------
    adapter:
        The Provider adapter the Executor runs on.
    budget_guard:
        Optional zero-arg predicate returning ``True`` while budget remains. When
        it returns ``False`` :meth:`advance` raises :class:`BudgetExhaustedError`
        *without* invoking the model.
    sandbox:
        Optional predicate ``(ExecutorAction) -> bool`` vetting each proposed
        action; a falsey result raises :class:`SandboxViolation`.
    """

    def __init__(
        self,
        adapter: ProviderAdapter,
        *,
        budget_guard: Callable[[], bool] | None = None,
        sandbox: Callable[[ExecutorAction], bool] | None = None,
    ) -> None:
        self._adapter = adapter
        self._budget_guard = budget_guard
        self._sandbox = sandbox

    # -- R3.1 advance; R2.4 / sandbox / budget constraints -------------------
    def advance(
        self,
        project: Project,
        constitution: ProjectConstitution,
        ledgers: Any = None,
        *,
        directive: str = "",
    ) -> ExecutorOutput:
        """Advance the project one step (R3.1).

        Returns an :class:`ExecutorOutput` carrying either the action taken or a
        Decision_Request emitted at a fork. The output is bound to the active
        ``constitution_version`` (R2.8).

        When ``directive`` is non-empty it carries a corrective instruction (e.g.
        a Verifier-driven correction directive, R9.4) that is surfaced in the
        prompt so the Executor addresses it on this step (closes verify→revise).

        Raises
        ------
        BudgetExhaustedError
            If the budget guard denies execution (checked before any model call).
        ResourceConstraintViolation
            If the proposed action requires the GPU but the constitution's
            resource_constraints forbid it (R2.4).
        SandboxViolation
            If the sandbox predicate rejects the proposed action.
        RoleOutputError
            If the model output cannot be parsed / validated.
        """
        # budget gate first: don't even spend a call if there's no budget.
        if self._budget_guard is not None and not self._budget_guard():
            raise BudgetExhaustedError(
                "executor advance denied: budget guard reports no remaining budget"
            )

        prompt: Prompt = build_executor_prompt(
            project,
            constitution,
            ledgers_summary=_summarize_ledgers(ledgers),
            directive=directive,
        )
        completion = self._adapter.invoke(Role.EXECUTOR, prompt)
        data = parse_json_object(completion.text)

        action = self._parse_action(data)
        decision_request = self._parse_decision_request(data)
        claim = self._parse_claim(data)

        # resource_constraints: confine to non-GPU work when GPU is disallowed (R2.4)
        if (
            action is not None
            and action.requires_gpu
            and not constitution.resource_constraints.allow_gpu
        ):
            raise ResourceConstraintViolation(
                "action requires GPU but constitution resource_constraints forbid "
                "GPU work; Executor is confined to non-GPU tasks (R2.4)"
            )

        # sandbox vetting of the concrete action.
        if action is not None and self._sandbox is not None and not self._sandbox(action):
            raise SandboxViolation(
                f"sandbox rejected action of kind '{action.kind}'"
            )

        return ExecutorOutput(
            constitution_version=constitution.version,  # bind active version (R2.8)
            narrative=str(data.get("narrative", "")),
            action=action,
            decision_request=decision_request,
            claim=claim,
        )

    # -- deterministic parsing helpers ---------------------------------------
    @staticmethod
    def _parse_action(data: dict[str, Any]) -> ExecutorAction | None:
        raw = data.get("action")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise RoleOutputError("executor 'action' must be a JSON object")
        try:
            return ExecutorAction(**raw)
        except ValidationError as exc:
            raise RoleOutputError(f"malformed executor action: {exc}") from exc

    @staticmethod
    def _parse_decision_request(data: dict[str, Any]) -> DecisionRequest | None:
        raw = data.get("decision_request")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise RoleOutputError("executor 'decision_request' must be a JSON object")
        try:
            # Pydantic enforces all R6.1 fixed fields are present and well-formed.
            return DecisionRequest(**raw)
        except ValidationError as exc:
            raise RoleOutputError(
                f"incomplete/malformed Decision_Request at fork point: {exc}"
            ) from exc

    @staticmethod
    def _parse_claim(data: dict[str, Any]) -> ExecutorClaim | None:
        raw = data.get("claim")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise RoleOutputError("executor 'claim' must be a JSON object")
        try:
            return ExecutorClaim(**raw)
        except ValidationError as exc:
            raise RoleOutputError(f"malformed executor claim: {exc}") from exc


def _summarize_ledgers(ledgers: Any) -> str:
    """Best-effort, deterministic one-line ledger summary for prompt context."""
    if ledgers is None:
        return ""
    return str(ledgers)
