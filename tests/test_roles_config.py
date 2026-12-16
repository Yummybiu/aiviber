"""Unit tests for three-role prompt config + context injection (task 12.1, Req 3).

Covers:
* distinct role responsibility prompts, Supervisor != Executor (R3.1/R3.2/R3.3);
* context injection of Project + constitution (incl. constitution_version) and
  the triggering Decision_Request (R3.4 / R2.8);
* configuration-time validation: abort startup naming the unavailable model and
  its role when a role model is unconfigured, capability-inadequate or
  unavailable (R3.6); Verifier defaults to the Supervisor backend memoryless
  (R1.9).
"""

from __future__ import annotations

import pytest

from dual_ai_orchestrator.cognitive_plane import (
    EXECUTOR_SYSTEM_PROMPT,
    SEVEN_VERIFIER_CHECKS,
    SUPERVISOR_SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    RoleConfigError,
    build_executor_prompt,
    build_supervisor_prompt,
    build_verifier_prompt,
    configure_roles,
    constitution_context,
)
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    DecisionRequest,
    Option,
    Project,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    VerifierPackage,
)
from dual_ai_orchestrator.providers.interface import Capability, Role
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _project() -> Project:
    return Project(
        project_id="proj-1",
        goal="diagnose SAM2 long-video memory failure",
        field="computer vision",
        artifact_type="paper_draft",
        iteration_limit=20,
        executor_provider=ProviderRef(provider="openai", model="gpt-4o"),
        supervisor_provider=ProviderRef(provider="anthropic", model="claude-3-opus"),
    )


def _constitution(version: int = 4) -> ProjectConstitution:
    return ProjectConstitution(
        version=version,
        identity="vision researcher",
        central_question="why does SAM2 lose memory?",
        primary_claim="memory decay caused by X",
        publication_target="CVPR 2026",
        ethics_policy="no fabrication",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.MECHANISM_HYPOTHESIS),
        priority=["correctness"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )


def _decision_request() -> DecisionRequest:
    return DecisionRequest(
        current_objective="pick baseline",
        completed="ran sanity check",
        decision_to_make="which baseline to compare against",
        options=[Option(option_id="A", description="baseline A")],
        evidence_per_option={"A": "cited in paper X"},
        cost_and_duration="1h",
        reversibility="reversible",
        main_uncertainty="fairness of comparison",
        recommended_choice="A",
        if_postponed="blocks experiment",
    )


def _package() -> VerifierPackage:
    return VerifierPackage(
        constitution_version=4,
        claim_under_review="memory decays with frame distance",
        claim_level=ClaimLevel.INTERPRETATION,
        raw_evidence_references=["ev://1"],
        experiment_configs=["cfg"],
        result_hashes=["h1"],
        statistical_summaries={"p": 0.01},
        relevant_citations=["doi:1"],
        known_limitations=["small n"],
        requested_verdict_schema={"type": "object"},
    )


# ---------------------------------------------------------------------------
# Distinct role prompts (R3.1 / R3.2 / R3.3)
# ---------------------------------------------------------------------------


def test_supervisor_prompt_differs_from_executor_prompt():
    # R3.2 final clause: the Supervisor prompt must differ from the Executor's.
    assert SUPERVISOR_SYSTEM_PROMPT != EXECUTOR_SYSTEM_PROMPT
    assert VERIFIER_SYSTEM_PROMPT != EXECUTOR_SYSTEM_PROMPT
    assert VERIFIER_SYSTEM_PROMPT != SUPERVISOR_SYSTEM_PROMPT


def test_role_prompts_carry_their_responsibilities():
    assert "Decision_Request" in EXECUTOR_SYSTEM_PROMPT  # R3.1
    assert "triage" in SUPERVISOR_SYSTEM_PROMPT.lower()  # R3.2
    assert "memoryless" in VERIFIER_SYSTEM_PROMPT.lower()  # R3.3
    # R3.3: Verifier must not continue the Executor narrative.
    assert "MUST NOT continue" in VERIFIER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Context injection (R3.4 / R2.3 / R2.8)
# ---------------------------------------------------------------------------


def test_constitution_context_includes_version():
    ctx = constitution_context(_constitution(version=7))
    assert ctx["constitution_version"] == 7
    assert ctx["claim_policy"]["max_claim_level"] == "mechanism_hypothesis"


def test_executor_prompt_injects_project_and_constitution():
    prompt = build_executor_prompt(_project(), _constitution(version=5))
    assert prompt.system == EXECUTOR_SYSTEM_PROMPT
    assert prompt.context["project"]["project_id"] == "proj-1"
    assert prompt.context["constitution"]["constitution_version"] == 5


def test_supervisor_prompt_injects_triggering_decision_request():
    dr = _decision_request()
    prompt = build_supervisor_prompt(dr, _project(), _constitution(version=6))
    assert prompt.system == SUPERVISOR_SYSTEM_PROMPT
    # R3.4: the triggering Decision_Request is injected in full.
    assert prompt.context["decision_request"]["decision_to_make"] == dr.decision_to_make
    assert prompt.context["constitution"]["constitution_version"] == 6


def test_verifier_prompt_contains_only_package_and_seven_checks():
    prompt = build_verifier_prompt(_package())
    assert prompt.system == VERIFIER_SYSTEM_PROMPT
    # input isolation: context carries only the package projection.
    assert set(prompt.context) == {"verifier_package"}
    assert prompt.context["verifier_package"]["claim_under_review"]
    # seven checks surfaced (R9.2)
    for check in SEVEN_VERIFIER_CHECKS:
        assert check in prompt.user
    assert len(SEVEN_VERIFIER_CHECKS) == 7


# ---------------------------------------------------------------------------
# configure_roles: success paths (R1.9)
# ---------------------------------------------------------------------------


def test_configure_roles_all_available():
    cfg = configure_roles(
        executor=FakeProviderAdapter(name="exec"),
        supervisor=FakeProviderAdapter(name="sup"),
        verifier=FakeProviderAdapter(name="ver"),
    )
    assert cfg.executor_adapter.name == "exec"
    assert cfg.verifier_adapter.name == "ver"
    assert cfg.verifier_uses_supervisor_backend is False
    assert cfg.verifier_stateless is True


def test_configure_roles_verifier_defaults_to_supervisor_backend():
    # R1.9: no separate Verifier backend -> reuse Supervisor backend, memoryless.
    sup = FakeProviderAdapter(name="sup")
    cfg = configure_roles(executor=FakeProviderAdapter(name="exec"), supervisor=sup)
    assert cfg.verifier_adapter is sup
    assert cfg.verifier_uses_supervisor_backend is True
    assert cfg.verifier_stateless is True


# ---------------------------------------------------------------------------
# configure_roles: abort paths (R3.6)
# ---------------------------------------------------------------------------


def test_configure_roles_aborts_when_executor_unconfigured():
    with pytest.raises(RoleConfigError) as exc:
        configure_roles(executor=None, supervisor=FakeProviderAdapter())
    assert exc.value.role is Role.EXECUTOR
    assert "未配置" in str(exc.value)


def test_configure_roles_aborts_when_a_model_unavailable_naming_role():
    bad = FakeProviderAdapter(name="down-model", available=False)
    with pytest.raises(RoleConfigError) as exc:
        configure_roles(executor=FakeProviderAdapter(), supervisor=bad)
    # error names the unavailable model AND its role (R3.6)
    assert exc.value.role is Role.SUPERVISOR
    assert "down-model" in str(exc.value)
    assert "不可用" in str(exc.value)


def test_configure_roles_aborts_when_verifier_lacks_stateless_capability():
    # A Verifier backend without STATELESS_SESSION cannot run memoryless (R3.5).
    weak = FakeProviderAdapter(
        name="weak-ver",
        provided_capabilities=frozenset({Capability.LONG_CONTEXT}),
    )
    with pytest.raises(RoleConfigError) as exc:
        configure_roles(
            executor=FakeProviderAdapter(),
            supervisor=FakeProviderAdapter(),
            verifier=weak,
        )
    assert exc.value.role is Role.VERIFIER
    assert "STATELESS_SESSION" in str(exc.value)


def test_configure_roles_does_not_mutate_inputs_on_abort():
    exec_adapter = FakeProviderAdapter(name="exec")
    with pytest.raises(RoleConfigError):
        configure_roles(executor=exec_adapter, supervisor=None)
    # existing configuration unchanged (R3.6): adapter untouched, no calls made.
    assert exec_adapter.call_count == 0
    assert exec_adapter.name == "exec"
