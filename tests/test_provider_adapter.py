"""Unit tests for the ProviderAdapter interface and capability validation.

Spec task 10.1 (non-PBT). Covers:

* the fake adapter structurally satisfies the ``ProviderAdapter`` Protocol;
* capability validation passes when the provider advertises everything a role
  needs (R20.5 / R3.6);
* capability validation rejects and *names the missing capabilities* when the
  provider is under-equipped (R20.5 / R3.6);
* the unified invoke/health_check return the canonical support types.
"""

from __future__ import annotations

import pytest

from dual_ai_orchestrator.providers import (
    Capability,
    CapabilityValidationError,
    Completion,
    ProviderAdapter,
    ProviderHealth,
    Prompt,
    Role,
    missing_capabilities,
    required_capabilities_for,
    validate_capabilities,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


# --- Protocol conformance ----------------------------------------------------
def test_fake_adapter_satisfies_protocol() -> None:
    adapter = FakeProviderAdapter()
    assert isinstance(adapter, ProviderAdapter)
    # Required members are present.
    assert isinstance(adapter.name, str)
    assert callable(adapter.capabilities)
    assert callable(adapter.invoke)
    assert callable(adapter.health_check)


def test_invoke_returns_completion_with_role_and_stateless() -> None:
    adapter = FakeProviderAdapter(scripted_responses=["draft"])
    completion = adapter.invoke(Role.VERIFIER, Prompt.of("review this"), stateless=True)
    assert isinstance(completion, Completion)
    assert completion.role is Role.VERIFIER
    assert completion.text == "draft"
    assert completion.stateless is True
    assert completion.provider_name == "fake"


def test_invoke_accepts_plain_strings_for_role_and_prompt() -> None:
    # Backwards-compatible ergonomics: string role/prompt are coerced.
    adapter = FakeProviderAdapter(scripted_responses=["hi"])
    completion = adapter.invoke("executor", "prompt")
    assert completion.role is Role.EXECUTOR
    assert completion.text == "hi"


def test_health_check_returns_provider_health() -> None:
    assert FakeProviderAdapter().health_check() == ProviderHealth(available=True)
    assert FakeProviderAdapter(available=False).health_check().available is False


# --- Capability validation: success path -------------------------------------
def test_required_capabilities_per_role() -> None:
    # Verifier must run memoryless (R3.5 / R9.3 / R30).
    assert Capability.STATELESS_SESSION in required_capabilities_for(Role.VERIFIER)
    assert Capability.LONG_CONTEXT in required_capabilities_for(Role.EXECUTOR)


@pytest.mark.parametrize("role", list(Role))
def test_validate_passes_when_fully_capable(role: Role) -> None:
    # Default fake advertises every capability, so every role validates.
    adapter = FakeProviderAdapter()
    validate_capabilities(role, adapter)  # must not raise


def test_validate_passes_with_exact_required_capabilities() -> None:
    adapter = FakeProviderAdapter(
        provided_capabilities=frozenset(required_capabilities_for(Role.VERIFIER))
    )
    validate_capabilities(Role.VERIFIER, adapter)  # must not raise


# --- Capability validation: rejection path (R20.5 / R3.6) --------------------
def test_validate_rejects_and_names_missing_capability() -> None:
    # A backend without a memoryless-session capability cannot serve Verifier.
    adapter = FakeProviderAdapter(
        name="weak-backend",
        provided_capabilities=frozenset({Capability.LONG_CONTEXT}),
    )
    with pytest.raises(CapabilityValidationError) as exc_info:
        validate_capabilities(Role.VERIFIER, adapter)

    err = exc_info.value
    assert err.missing == frozenset({Capability.STATELESS_SESSION})
    assert err.role is Role.VERIFIER
    assert err.provider_name == "weak-backend"
    # The error message must name the missing capability (actionable rejection).
    assert "STATELESS_SESSION" in str(err)
    assert "weak-backend" in str(err)


def test_validate_reports_all_missing_capabilities() -> None:
    adapter = FakeProviderAdapter(provided_capabilities=frozenset())
    required = {Capability.LONG_CONTEXT, Capability.TOOL_USE}
    with pytest.raises(CapabilityValidationError) as exc_info:
        validate_capabilities(Role.EXECUTOR, adapter, required=required)
    assert exc_info.value.missing == frozenset(required)


def test_missing_capabilities_helper() -> None:
    missing = missing_capabilities(
        required={Capability.LONG_CONTEXT, Capability.STATELESS_SESSION},
        available={Capability.LONG_CONTEXT},
    )
    assert missing == frozenset({Capability.STATELESS_SESSION})
    # Nothing missing when fully covered.
    assert missing_capabilities({Capability.LONG_CONTEXT}, {Capability.LONG_CONTEXT}) == frozenset()
