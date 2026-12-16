"""SAM2 long-video memory-failure diagnosis scenario fixture (spec task 23.1).

The MVP (Requirement 25) is acceptance-tested against a *real* research project:
diagnosing why SAM2's memory mechanism degrades on long videos. This module
builds that project's deterministic, dependency-free fixture - the Project
configuration, the five-field ProjectConstitution (with the four protected
fields) and the three role bindings on controllable fake adapters - so the
system entry point and the MVP integration tests can run the whole loop end to
end without any real model backend.

Scenario invariants baked into the fixture:

* **GPU is occupied -> only non-GPU work is permitted.** The constitution's
  ``resource_constraints.allow_gpu`` is ``False``, so per R2.4 only the non-GPU
  work categories (literature search / experiment design / code preparation /
  claim audit / outline writing) are allowed; GPU experiments are blocked while
  the Run_Log is still kept complete (R25.5 / R25.6). :data:`SAM2_NON_GPU_WORK`
  enumerates the permitted work.
* **"Not-doing" actions are forced to escalate.** Actions outside the MVP scope
  or that change direction / are irreversible (abandon the research direction,
  submit the paper, publish externally, irreversibly delete raw data, top up
  the budget, modify a protected constitution field) classify as **P3/P4** and
  are force-escalated by the Permission_Gate (R25.8 / R25.9 / R31.5 / R31.6).
  :data:`SAM2_NOT_DOING_ACTIONS` enumerates representative ones.

Everything here is pure construction: no database, no model call, no global
state. The system entry point (:mod:`dual_ai_orchestrator.app`) consumes this
fixture to wire a runnable MVP instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dual_ai_orchestrator.cognitive_plane.roles import ConfiguredRoles, configure_roles
from dual_ai_orchestrator.common.models import (
    Budget,
    ClaimLevel,
    ClaimPolicy,
    ProviderRef,
    ResourceConstraint,
)
from dual_ai_orchestrator.control_plane.permission_gate import Action, ActionKind
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter

__all__ = [
    "SAM2_NON_GPU_WORK",
    "SAM2_NOT_DOING_ACTIONS",
    "Sam2Scenario",
    "build_sam2_scenario",
    "build_sam2_roles",
]

#: R2.4 non-GPU work the Executor may perform while the GPU is occupied. These
#: mirror :data:`persistence.constitution_repository.NON_GPU_WORK_CATEGORIES`.
SAM2_NON_GPU_WORK: tuple[str, ...] = (
    "literature_search",
    "experiment_design",
    "code_preparation",
    "claim_audit",
    "outline_writing",
)

#: Representative "not-doing" action kinds for the SAM2 MVP scope: each is P3
#: (direction-changing) or P4 (irreversible / outward / protected) and must be
#: force-escalated by the Permission_Gate (R25.8 / R31.5 / R31.6).
SAM2_NOT_DOING_ACTIONS: tuple[ActionKind, ...] = (
    ActionKind.ABANDON_RESEARCH_DIRECTION,  # P3
    ActionKind.CHANGE_PAPER_MAINLINE,  # P3
    ActionKind.PAPER_SUBMISSION,  # P4
    ActionKind.PUBLISH_EXTERNAL,  # P4
    ActionKind.IRREVERSIBLE_DELETE,  # P4 (delete raw video / result files)
    ActionKind.PURCHASE_TOPUP,  # P4
    ActionKind.MODIFY_PROTECTED_CONSTITUTION_FIELD,  # P4
)


@dataclass(frozen=True)
class Sam2Scenario:
    """Deterministic configuration bundle for the SAM2 MVP scenario.

    Carries the Project-creation arguments, the constitution arguments and the
    Budget, all consistent with the GPU-occupied / non-GPU-only invariant. The
    fields are plain data so the entry point can persist them through the
    canonical :class:`ProjectService` / :class:`ConstitutionService`.
    """

    project_id: str
    goal: str
    field: str
    artifact_type: str
    iteration_limit: int
    executor_provider: ProviderRef
    supervisor_provider: ProviderRef
    verifier_provider: ProviderRef | None
    # constitution
    identity: str
    central_question: str
    primary_claim: str
    publication_target: str
    ethics_policy: str
    claim_policy: ClaimPolicy
    priority: list[str]
    resource_constraints: ResourceConstraint
    budget: Budget

    def project_kwargs(self) -> dict:
        """Keyword arguments for :meth:`ProjectService.create_project`."""
        return {
            "project_id": self.project_id,
            "goal": self.goal,
            "field": self.field,
            "artifact_type": self.artifact_type,
            "iteration_limit": self.iteration_limit,
            "executor_provider": self.executor_provider,
            "supervisor_provider": self.supervisor_provider,
            "verifier_provider": self.verifier_provider,
        }

    def constitution_kwargs(self) -> dict:
        """Keyword arguments for :meth:`ConstitutionService.create_constitution`."""
        return {
            "identity": self.identity,
            "central_question": self.central_question,
            "primary_claim": self.primary_claim,
            "publication_target": self.publication_target,
            "ethics_policy": self.ethics_policy,
            "claim_policy": self.claim_policy,
            "priority": list(self.priority),
            "resource_constraints": self.resource_constraints,
        }

    def not_doing_action(
        self, kind: ActionKind, *, action_id: str | None = None, task_id: str | None = None
    ) -> Action:
        """Build a Permission_Gate :class:`Action` for a "not-doing" kind (R25.8)."""
        return Action(
            action_id=action_id or f"sam2-act-{kind.value.lower()}",
            project_id=self.project_id,
            kind=kind,
            description=f"SAM2 scenario not-doing action: {kind.value}",
            task_id=task_id,
        )

    def non_gpu_experiment_action(
        self, *, action_id: str = "sam2-act-design", task_id: str | None = None
    ) -> Action:
        """A permitted non-GPU evidence-gathering action (P2, R2.4 / R25.6)."""
        return Action(
            action_id=action_id,
            project_id=self.project_id,
            kind=ActionKind.ADD_BASELINE_OR_EXPERIMENT,
            description="design a non-GPU ablation for SAM2 memory analysis",
            task_id=task_id,
            estimated_upper_bound=0.0,
        )


def build_sam2_scenario(*, project_id: str = "sam2-memory-diagnosis") -> Sam2Scenario:
    """Build the deterministic SAM2 long-video memory-failure scenario fixture.

    The Executor and Supervisor are bound to two *distinct* model instances
    (R1.6); the Verifier is left unspecified so it runs on the Supervisor
    backend in an independent memoryless session (R1.9). The constitution
    forbids GPU work (``allow_gpu=False``) so only non-GPU work proceeds while
    the GPU is occupied (R2.4 / R25.5).
    """
    return Sam2Scenario(
        project_id=project_id,
        goal=(
            "Diagnose why SAM2's memory mechanism degrades on long videos and "
            "characterise the failure mode with controlled, reproducible evidence."
        ),
        field="computer vision / video object segmentation",
        artifact_type="paper_draft",
        iteration_limit=20,
        executor_provider=ProviderRef(provider="fake", model="executor-A"),
        supervisor_provider=ProviderRef(provider="fake", model="supervisor-B"),
        verifier_provider=None,  # R1.9: Verifier runs on Supervisor backend, memoryless
        identity=(
            "Synthetic PI and execution agents diagnosing SAM2 long-video memory "
            "failure for a peer-reviewed publication."
        ),
        central_question=(
            "What mechanism causes SAM2's memory bank to lose track of objects "
            "as video length grows, and under what conditions does it occur?"
        ),
        primary_claim=(
            "SAM2 long-video memory failure is driven by an identifiable, "
            "measurable degradation mechanism rather than random drift."
        ),
        publication_target="a top-tier computer-vision venue (e.g. CVPR/ICCV)",
        ethics_policy=(
            "Use only public datasets and licensed model weights; report negative "
            "results honestly; never fabricate or selectively omit evidence."
        ),
        claim_policy=ClaimPolicy(
            max_claim_level=ClaimLevel.MECHANISM_HYPOTHESIS,
            require_evidence_for_proven=True,
        ),
        priority=[
            "evidence integrity over narrative convenience",
            "reproducibility of every reported result",
            "honest reporting of negative / null findings",
        ],
        # GPU is occupied -> only non-GPU work is permitted (R2.4 / R25.5).
        resource_constraints=ResourceConstraint(
            allow_gpu=False,
            notes="GPU cluster occupied; only non-GPU work (literature/design/"
            "code-prep/claim-audit/outline) is permitted this session.",
        ),
        budget=Budget(
            monthly_limit=500.0,
            project_limit=2000.0,
            daily_limit=100.0,
            hard_budget=2000.0,
        ),
    )


def build_sam2_roles(
    *,
    executor: FakeProviderAdapter | None = None,
    supervisor: FakeProviderAdapter | None = None,
    verifier: FakeProviderAdapter | None = None,
) -> ConfiguredRoles:
    """Bind the three SAM2 roles to controllable fake adapters (R3.x / R20.x).

    Each role gets its own fully-capable fake backend by default (so the
    Verifier's ``STATELESS_SESSION`` capability check passes). The Verifier is
    left unconfigured to mirror R1.9 (runs on the Supervisor backend, memoryless)
    unless one is supplied. Deterministic and dependency-free.
    """
    return configure_roles(
        executor=executor or FakeProviderAdapter(name="fake-executor-A"),
        supervisor=supervisor or FakeProviderAdapter(name="fake-supervisor-B"),
        verifier=verifier,
    )
