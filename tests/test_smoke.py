"""Smoke tests for the project scaffold (spec task 1.1).

These verify the toolchain (pydantic v2, pytest, hypothesis) and the reusable
test bases (fake provider adapter, deterministic stub, Hypothesis presets) are
wired correctly. They are intentionally minimal - no business logic from later
tasks is exercised here.
"""

from __future__ import annotations

import pydantic
from hypothesis import given
from hypothesis import strategies as st

import dual_ai_orchestrator
from dual_ai_orchestrator.common import COMMON_SETTINGS, DeterministicJudgmentStub
from dual_ai_orchestrator.providers import (
    FakeProviderAdapter,
    ProviderUnavailableError,
)


def test_package_importable() -> None:
    assert dual_ai_orchestrator.__version__ == "0.1.0"


def test_pydantic_is_v2() -> None:
    assert pydantic.VERSION.startswith("2.")


def test_all_planes_importable() -> None:
    # Each scaffolded plane/package must import cleanly.
    import dual_ai_orchestrator.cognitive_plane  # noqa: F401
    import dual_ai_orchestrator.control_plane  # noqa: F401
    import dual_ai_orchestrator.persistence  # noqa: F401
    import dual_ai_orchestrator.providers  # noqa: F401


def test_fake_provider_scripted_and_records_calls() -> None:
    adapter = FakeProviderAdapter(scripted_responses=["hello", "world"])
    first = adapter.invoke("executor", "prompt-1")
    second = adapter.invoke("supervisor", "prompt-2", stateless=True)
    assert first.text == "hello"
    assert second.text == "world"
    assert second.stateless is True
    assert adapter.call_count == 2
    # Exhausted scripts return a deterministic empty string, never random data.
    assert adapter.invoke("verifier", "prompt-3").text == ""


def test_fake_provider_fault_injection() -> None:
    adapter = FakeProviderAdapter(available=False)
    assert adapter.health_check().available is False
    try:
        adapter.invoke("executor", "x")
    except ProviderUnavailableError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError("expected ProviderUnavailableError")


def test_deterministic_stub_lookup() -> None:
    stub = DeterministicJudgmentStub(verdicts={"is_causal": False}, default="unknown")
    assert stub.judge("is_causal") is False
    assert stub.judge("missing") == "unknown"
    assert stub.query_count == 2


# A trivial property test to confirm Hypothesis + the common preset work.
# Feature: dual-ai-research-orchestrator, Property 0 (scaffold smoke, not a spec property)
@COMMON_SETTINGS
@given(st.integers())
def test_hypothesis_preset_runs(n: int) -> None:
    assert n + 0 == n
