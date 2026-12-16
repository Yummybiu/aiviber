"""Shared pytest + Hypothesis configuration (spec task 1.1).

Registers named Hypothesis profiles matching the design Testing Strategy
(``max_examples=100`` baseline; a higher-iteration ``critical`` profile for
idempotency / recovery / ledger / budget invariants) and exposes reusable
fixtures for the fake provider adapter and the deterministic judgment stub so
later property-test tasks can depend on a dependency-free, repeatable backend.
"""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, settings

from dual_ai_orchestrator.common.deterministic import DeterministicJudgmentStub
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter

# --- Hypothesis profiles -----------------------------------------------------
_COMMON_KWARGS = {"deadline": None, "suppress_health_check": [HealthCheck.too_slow]}

settings.register_profile("default", max_examples=100, **_COMMON_KWARGS)
settings.register_profile("critical", max_examples=500, **_COMMON_KWARGS)
settings.register_profile("ci", max_examples=200, **_COMMON_KWARGS)
settings.register_profile("dev", max_examples=25, **_COMMON_KWARGS)
settings.load_profile("default")


# --- Reusable fixtures -------------------------------------------------------
@pytest.fixture
def fake_provider() -> FakeProviderAdapter:
    """A fresh, controllable fake model backend for each test."""
    return FakeProviderAdapter()


@pytest.fixture
def deterministic_stub() -> DeterministicJudgmentStub:
    """A fresh deterministic AI-judgment stub for each test."""
    return DeterministicJudgmentStub()
