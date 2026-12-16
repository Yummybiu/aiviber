"""Property 24 - control plane independent of any single Provider (task 10.4).

# Feature: dual-ai-research-orchestrator, Property 24

Validates: Requirements 4.6, 20.3, 20.4, 20.2, 20.5.

For any provider pool with arbitrary availability - including every provider
unavailable - the deterministic control plane stays alive: failover selection
never crashes (R4.6), it selects the first available provider following the
primary -> finite retries -> switch-to-backup ladder (R20.4), and when every
provider is unavailable it escalates to a human through the recovery hook
(R4.6 / R20.4) rather than raising. A backend whose health probe raises is
treated as unavailable, never crashing the control plane (R20.3). Selection is
deterministic: identical inputs produce identical results.

Provider backends are deterministic fakes; the control plane holds only the
ProviderAdapter abstraction (no provider SDK).
"""

from __future__ import annotations

from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.control_plane import (
    ProviderFailoverCoordinator,
    ProviderPool,
    RecordingEscalationHook,
    RecoveryStrategy,
    SelectionStatus,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
from dual_ai_orchestrator.providers.interface import ProviderHealth, Role

T0 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class _Exploding(FakeProviderAdapter):
    """A backend whose health probe raises (must be treated as unavailable)."""

    def health_check(self) -> ProviderHealth:  # type: ignore[override]
        raise RuntimeError("boom")


def _coordinator() -> tuple[ProviderFailoverCoordinator, RecordingEscalationHook]:
    hook = RecordingEscalationHook()
    strategy = RecoveryStrategy(escalation_hook=hook, clock=lambda: T0)
    # Use the default safe health checker so a raising backend degrades to
    # "unavailable" rather than crashing the control plane (R20.3 / R4.6).
    return ProviderFailoverCoordinator(strategy), hook


# Each provider is (available_baseline, explodes_on_health_check).
_PROVIDERS = st.lists(
    st.tuples(st.booleans(), st.booleans()),
    min_size=1,
    max_size=5,
)


def _build_pool(specs: list[tuple[bool, bool]]) -> tuple[ProviderPool, list[bool]]:
    adapters = []
    effective_available: list[bool] = []
    for i, (available, explodes) in enumerate(specs):
        name = f"prov-{i}"
        if explodes:
            adapters.append(_Exploding(name=name, available=available))
            effective_available.append(False)  # a raising probe == unavailable
        else:
            adapters.append(FakeProviderAdapter(name=name, available=available))
            effective_available.append(available)
    return ProviderPool.of(Role.EXECUTOR, *adapters), effective_available


@settings(max_examples=100)
@given(specs=_PROVIDERS)
def test_control_plane_survives_any_provider_availability(
    specs: list[tuple[bool, bool]],
) -> None:
    pool, effective = _build_pool(specs)
    coord, hook = _coordinator()

    # R4.6: the control plane never crashes regardless of provider state.
    sel = coord.select("task-1", pool, now=T0)

    if any(effective):
        # R20.4: a usable provider is selected (the first available one).
        assert sel.status is SelectionStatus.SELECTED
        assert sel.provider is not None
        first_available = effective.index(True)
        assert sel.provider_name == f"prov-{first_available}"
        # switched iff the chosen provider was not the primary.
        assert sel.switched == (first_available != 0)
        assert hook.calls == []
    else:
        # R4.6 / R20.4: all unavailable -> escalate to a human, stay available.
        assert sel.status is SelectionStatus.ESCALATED
        assert sel.provider is None
        assert sel.escalation_ref is not None
        assert len(hook.calls) == 1


@settings(max_examples=100)
@given(specs=_PROVIDERS)
def test_selection_is_deterministic(specs: list[tuple[bool, bool]]) -> None:
    def run():
        pool, _ = _build_pool(specs)
        coord, _ = _coordinator()
        return coord.select("task-1", pool, now=T0)

    a, b = run(), run()
    assert a.status == b.status
    assert a.provider_name == b.provider_name
    assert a.switched == b.switched
    assert a.retries_used == b.retries_used
    assert [(p.provider_name, p.available) for p in a.probes] == [
        (p.provider_name, p.available) for p in b.probes
    ]
