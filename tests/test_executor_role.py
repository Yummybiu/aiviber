"""Unit tests for the Executor role wrapper (spec task 12.2, Req 3.1 / Req 2.4).

The Executor advances the project and emits a structured Decision_Request at
forks; it is constrained by sandbox, budget and the constitution's
resource_constraints. The model is a scripted fake adapter so parsing /
constraint logic is exercised deterministically.
"""

from __future__ import annotations

import json

import pytest

from dual_ai_orchestrator.cognitive_plane import (
    BudgetExhaustedError,
    ExecutorAction,
    ExecutorRole,
    ResourceConstraintViolation,
    RoleOutputError,
    SandboxViolation,
)
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    Project,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
from dual_ai_orchestrator.providers.interface import Role


def _project() -> Project:
    return Project(
        project_id="p1",
        goal="g",
        field="f",
        artifact_type="paper_draft",
        executor_provider=ProviderRef(provider="openai", model="gpt-4o"),
        supervisor_provider=ProviderRef(provider="anthropic", model="claude-3-opus"),
    )


def _constitution(*, allow_gpu: bool = False, version: int = 3) -> ProjectConstitution:
    return ProjectConstitution(
        version=version,
        identity="researcher",
        central_question="q",
        primary_claim="c",
        publication_target="venue",
        ethics_policy="ethics",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.PROVEN_CONCLUSION),
        priority=["p"],
        resource_constraints=ResourceConstraint(allow_gpu=allow_gpu),
    )


def _adapter(payload: dict) -> FakeProviderAdapter:
    return FakeProviderAdapter(scripted_responses=[json.dumps(payload)])


_FULL_DR = {
    "current_objective": "obj",
    "completed": "done",
    "decision_to_make": "choose path",
    "options": [{"option_id": "A", "description": "do A"}],
    "evidence_per_option": {"A": "evidence"},
    "cost_and_duration": "1h",
    "reversibility": "reversible",
    "main_uncertainty": "unc",
    "recommended_choice": "A",
    "if_postponed": "stalls",
}


# ---------------------------------------------------------------------------
# advance: action vs decision-request output
# ---------------------------------------------------------------------------


def test_advance_returns_action_when_not_at_fork():
    adapter = _adapter({"action": {"description": "ran literature search"}, "narrative": "n"})
    out = ExecutorRole(adapter).advance(_project(), _constitution())
    assert out.needs_decision is False
    assert out.action is not None
    assert out.action.description == "ran literature search"
    assert out.constitution_version == 3  # bound to active version (R2.8)
    # invoked under the EXECUTOR role.
    assert adapter.calls[0]["role"] is Role.EXECUTOR


def test_advance_emits_decision_request_at_fork():
    adapter = _adapter({"decision_request": _FULL_DR})
    out = ExecutorRole(adapter).advance(_project(), _constitution(version=9))
    assert out.needs_decision is True
    assert out.decision_request is not None
    assert out.decision_request.decision_to_make == "choose path"
    assert out.constitution_version == 9


def test_advance_rejects_incomplete_decision_request():
    incomplete = {k: v for k, v in _FULL_DR.items() if k != "recommended_choice"}
    adapter = _adapter({"decision_request": incomplete})
    with pytest.raises(RoleOutputError):
        ExecutorRole(adapter).advance(_project(), _constitution())


def test_advance_rejects_non_json_output():
    adapter = FakeProviderAdapter(scripted_responses=["not json at all"])
    with pytest.raises(RoleOutputError):
        ExecutorRole(adapter).advance(_project(), _constitution())


# ---------------------------------------------------------------------------
# resource_constraints (R2.4)
# ---------------------------------------------------------------------------


def test_advance_rejects_gpu_action_when_gpu_forbidden():
    adapter = _adapter({"action": {"description": "train model", "requires_gpu": True}})
    with pytest.raises(ResourceConstraintViolation):
        ExecutorRole(adapter).advance(_project(), _constitution(allow_gpu=False))


def test_advance_allows_gpu_action_when_gpu_permitted():
    adapter = _adapter({"action": {"description": "train model", "requires_gpu": True}})
    out = ExecutorRole(adapter).advance(_project(), _constitution(allow_gpu=True))
    assert out.action is not None and out.action.requires_gpu is True


# ---------------------------------------------------------------------------
# budget guard
# ---------------------------------------------------------------------------


def test_advance_denied_by_budget_guard_makes_no_model_call():
    adapter = _adapter({"action": {"description": "x"}})
    role = ExecutorRole(adapter, budget_guard=lambda: False)
    with pytest.raises(BudgetExhaustedError):
        role.advance(_project(), _constitution())
    assert adapter.call_count == 0  # gated before invoking the model


def test_advance_proceeds_when_budget_available():
    adapter = _adapter({"action": {"description": "x"}})
    role = ExecutorRole(adapter, budget_guard=lambda: True)
    out = role.advance(_project(), _constitution())
    assert out.action is not None


# ---------------------------------------------------------------------------
# sandbox
# ---------------------------------------------------------------------------


def test_advance_rejected_by_sandbox():
    adapter = _adapter({"action": {"description": "rm -rf", "kind": "shell"}})
    role = ExecutorRole(adapter, sandbox=lambda a: a.kind != "shell")
    with pytest.raises(SandboxViolation):
        role.advance(_project(), _constitution())


def test_advance_passes_sandbox():
    adapter = _adapter({"action": {"description": "read paper", "kind": "read"}})
    role = ExecutorRole(adapter, sandbox=lambda a: a.kind != "shell")
    out = role.advance(_project(), _constitution())
    assert isinstance(out.action, ExecutorAction)
