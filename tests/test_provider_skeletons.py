"""Unit tests for concrete provider adapter skeletons and fake fault hooks.

Spec task 10.2 (non-PBT). Covers:

* the three concrete skeletons (KiroCli / OpenAi / Claude) structurally satisfy
  the ``ProviderAdapter`` Protocol and expose a usable ``name`` / ``capabilities`` /
  ``health_check`` for configuration validation and Runtime_Governor probing;
* importing the provider package / adapter modules never imports a real provider
  SDK (control plane stays SDK-free: R4.6 / R20.3 / R20.4);
* ``invoke`` on a skeleton raises ``ProviderNotWiredError`` (real backend out of
  scope for task 10.2) and the deferred-import contract holds;
* capability validation accepts each skeleton for every role (R20.5 / R3.6);
* the controllable fake adapter's fault-injection hooks behave (unavailable /
  fail_on_calls / scripted responses / call recording / reset).
"""

from __future__ import annotations

import importlib
import sys

import pytest

from dual_ai_orchestrator.providers import (
    Capability,
    ClaudeAdapter,
    KiroCliAdapter,
    OpenAiAdapter,
    ProviderAdapter,
    ProviderHealth,
    ProviderNotWiredError,
    Prompt,
    Role,
    validate_capabilities,
)
from dual_ai_orchestrator.providers.fake import (
    FakeProviderAdapter,
    ProviderUnavailableError,
)

SKELETONS = [KiroCliAdapter, OpenAiAdapter, ClaudeAdapter]


# --- Protocol conformance & usable capabilities/health (R20.1/20.4/20.5) -----
@pytest.mark.parametrize("adapter_cls", SKELETONS)
def test_skeleton_satisfies_protocol(adapter_cls) -> None:
    adapter = adapter_cls()
    assert isinstance(adapter, ProviderAdapter)
    assert isinstance(adapter.name, str) and adapter.name
    assert callable(adapter.capabilities)
    assert callable(adapter.invoke)
    assert callable(adapter.health_check)


@pytest.mark.parametrize("adapter_cls", SKELETONS)
def test_capabilities_usable_and_advertise_stateless(adapter_cls) -> None:
    caps = adapter_cls().capabilities()
    assert isinstance(caps, set)
    # All three skeletons can serve a memoryless Verifier (R3.5 / R30).
    assert Capability.STATELESS_SESSION in caps
    assert Capability.LONG_CONTEXT in caps


@pytest.mark.parametrize("adapter_cls", SKELETONS)
def test_health_check_returns_provider_health_without_raising(adapter_cls) -> None:
    health = adapter_cls().health_check()
    assert isinstance(health, ProviderHealth)
    assert isinstance(health.available, bool)
    assert isinstance(health.detail, str)


# --- Capability validation works against the skeletons (R20.5 / R3.6) --------
@pytest.mark.parametrize("adapter_cls", SKELETONS)
@pytest.mark.parametrize("role", list(Role))
def test_validate_capabilities_accepts_skeleton_for_every_role(adapter_cls, role) -> None:
    validate_capabilities(role, adapter_cls())  # must not raise


# --- invoke is an explicit, well-typed "not wired" skeleton ------------------
@pytest.mark.parametrize("adapter_cls", SKELETONS)
def test_invoke_raises_provider_not_wired(adapter_cls) -> None:
    adapter = adapter_cls()
    with pytest.raises(ProviderNotWiredError):
        adapter.invoke(Role.EXECUTOR, Prompt.of("hello"))
    # It is a NotImplementedError subclass so callers can branch on it.
    assert issubclass(ProviderNotWiredError, NotImplementedError)


# --- Control plane stays SDK-free (R4.6 / R20.3 / R20.4) ---------------------
def test_importing_providers_does_not_import_real_sdk() -> None:
    # Re-import the package and adapter modules fresh; doing so must never pull
    # a real provider SDK into sys.modules.
    for mod in [
        "dual_ai_orchestrator.providers",
        "dual_ai_orchestrator.providers.openai",
        "dual_ai_orchestrator.providers.claude",
        "dual_ai_orchestrator.providers.kiro",
    ]:
        sys.modules.pop(mod, None)
    sys.modules.pop("openai", None)
    sys.modules.pop("anthropic", None)

    importlib.import_module("dual_ai_orchestrator.providers")
    importlib.import_module("dual_ai_orchestrator.providers.openai")
    importlib.import_module("dual_ai_orchestrator.providers.claude")

    assert "openai" not in sys.modules
    assert "anthropic" not in sys.modules


# --- Fake adapter fault-injection hooks --------------------------------------
def test_fake_unavailable_hook_raises_and_records_call() -> None:
    adapter = FakeProviderAdapter(available=False)
    with pytest.raises(ProviderUnavailableError):
        adapter.invoke(Role.EXECUTOR, Prompt.of("x"))
    # The attempt is still recorded for auditing / effect-count assertions.
    assert adapter.call_count == 1
    assert adapter.health_check().available is False


def test_fake_fail_on_calls_hook_targets_specific_calls() -> None:
    adapter = FakeProviderAdapter(
        scripted_responses=["a", "b", "c"],
        fail_on_calls=frozenset({2}),
    )
    assert adapter.invoke(Role.EXECUTOR, "p1").text == "a"
    with pytest.raises(ProviderUnavailableError):
        adapter.invoke(Role.EXECUTOR, "p2")
    # Call 3 succeeds; failure does not consume the response slot of later calls.
    assert adapter.invoke(Role.EXECUTOR, "p3").text == "c"
    assert adapter.call_count == 3


def test_fake_scripted_responses_then_empty_and_reset() -> None:
    adapter = FakeProviderAdapter(scripted_responses=["only"])
    assert adapter.invoke(Role.SUPERVISOR, "q").text == "only"
    # Exhausted script returns deterministic empty string (never random).
    assert adapter.invoke(Role.SUPERVISOR, "q2").text == ""
    assert adapter.call_count == 2
    adapter.reset()
    assert adapter.call_count == 0


def test_fake_records_role_prompt_and_stateless() -> None:
    adapter = FakeProviderAdapter(scripted_responses=["r"])
    adapter.invoke(Role.VERIFIER, Prompt.of("review"), stateless=True)
    record = adapter.calls[-1]
    assert record["role"] is Role.VERIFIER
    assert record["stateless"] is True
