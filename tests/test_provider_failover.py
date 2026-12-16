"""Unit tests for control-plane-independent provider failover (spec task 10.3).

Covers design.md decision 3 and Requirements 4.6 / 20.3 / 20.4:

* the control plane only holds the ``ProviderAdapter`` *abstraction* and imports
  no provider SDK (R20.3) - asserted structurally over the control_plane package;
* an available primary is selected directly, with no retries and no switch;
* an unavailable primary triggers the deterministic ladder *finite retries ->
  switch to the next backup* (R20.4 / R13.5), driven by the existing
  ``RecoveryStrategy`` (task 4.5), not a re-implemented copy;
* a primary that recovers within its finite retry budget is reused without a
  switch;
* when every provider is unavailable the control plane escalates through the
  recovery strategy's escalation hook (task 8 boundary) and stays available -
  it never raises (R4.6);
* a backend whose ``health_check`` raises is treated as unavailable and never
  crashes the control plane (R4.6 / R20.3);
* selection is deterministic: identical inputs produce identical results;
* the same ladder is reachable through ``RuntimeGovernor`` and routes its
  escalation through the real ``EscalationGateway`` (task 8 reuse).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import dual_ai_orchestrator.control_plane as control_plane
from dual_ai_orchestrator.control_plane.provider_failover import (
    ProviderFailoverCoordinator,
    ProviderPool,
    SelectionStatus,
    safe_health_check,
)
from dual_ai_orchestrator.control_plane.recovery_strategy import (
    DEFAULT_MAX_RETRIES,
    RecordingEscalationHook,
    RecoveryAction,
    RecoveryStrategy,
)
from dual_ai_orchestrator.control_plane.runtime_governor import RuntimeGovernor
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
from dual_ai_orchestrator.providers.interface import ProviderHealth, Role

T0 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# --- helpers ----------------------------------------------------------------
class ScriptedHealth:
    """Deterministic, stateful health checker for failover scenarios.

    ``available`` gives each provider's baseline availability by name (default
    ``True``). A provider listed in ``recover_after`` becomes available once it
    has been probed strictly more than the given number of times (to simulate a
    provider that comes back within its finite retry budget).
    """

    def __init__(
        self,
        available: dict[str, bool] | None = None,
        *,
        recover_after: dict[str, int] | None = None,
    ) -> None:
        self.available = available or {}
        self.recover_after = recover_after or {}
        self.probe_counts: dict[str, int] = {}

    def __call__(self, adapter) -> ProviderHealth:
        name = adapter.name
        self.probe_counts[name] = self.probe_counts.get(name, 0) + 1
        if name in self.recover_after and self.probe_counts[name] > self.recover_after[name]:
            return ProviderHealth(available=True, detail="recovered")
        return ProviderHealth(available=self.available.get(name, True))


def _coordinator(
    health: ScriptedHealth,
    *,
    hook: RecordingEscalationHook | None = None,
) -> tuple[ProviderFailoverCoordinator, RecordingEscalationHook]:
    hook = hook or RecordingEscalationHook()
    strategy = RecoveryStrategy(escalation_hook=hook, clock=lambda: T0)
    return ProviderFailoverCoordinator(strategy, health_checker=health), hook


def _pool(*names: str) -> ProviderPool:
    return ProviderPool.of(
        Role.EXECUTOR, *[FakeProviderAdapter(name=n) for n in names]
    )


# --- R20.3: control plane imports no provider SDK ---------------------------
def test_control_plane_imports_no_provider_sdk():
    pkg_dir = Path(control_plane.__file__).parent
    forbidden = ("import openai", "from openai", "import anthropic", "from anthropic")
    offenders: list[str] = []
    for py in pkg_dir.glob("*.py"):
        text = py.read_text(encoding="utf-8")
        for needle in forbidden:
            if needle in text:
                offenders.append(f"{py.name}: {needle}")
    assert offenders == [], f"control plane must not import a provider SDK: {offenders}"


# --- primary available ------------------------------------------------------
def test_available_primary_selected_without_retry_or_switch():
    coord, hook = _coordinator(ScriptedHealth({"primary": True}))
    sel = coord.select("task-1", _pool("primary", "backup"), now=T0)

    assert sel.status is SelectionStatus.SELECTED
    assert sel.provider_name == "primary"
    assert sel.switched is False
    assert sel.recovered_after_retry is False
    assert sel.retries_used == 0
    assert sel.escalation_ref is None
    assert hook.calls == []
    # exactly one probe (the primary), and it was available
    assert len(sel.probes) == 1
    assert sel.probes[0].provider_name == "primary" and sel.probes[0].available


# --- R20.4: finite retries then switch to backup ----------------------------
def test_unavailable_primary_retries_then_switches_to_backup():
    health = ScriptedHealth({"primary": False, "backup": True})
    coord, hook = _coordinator(health)
    sel = coord.select("task-1", _pool("primary", "backup"), now=T0)

    assert sel.status is SelectionStatus.SELECTED
    assert sel.provider_name == "backup"
    assert sel.switched is True
    assert sel.recovered_after_retry is False
    # finite retry budget exhausted on the primary before switching (R13.5)
    assert sel.retries_used == DEFAULT_MAX_RETRIES
    assert hook.calls == []
    # primary probed once initially + once per retry; backup probed once
    primary_probes = [p for p in sel.probes if p.provider_name == "primary"]
    assert len(primary_probes) == DEFAULT_MAX_RETRIES + 1
    assert all(p.available is False for p in primary_probes)


# --- primary recovers within its finite retry budget ------------------------
def test_primary_recovers_within_budget_is_reused_without_switch():
    # available is False at baseline but flips True after the 2nd probe.
    health = ScriptedHealth({"primary": False, "backup": True}, recover_after={"primary": 2})
    coord, hook = _coordinator(health)
    sel = coord.select("task-1", _pool("primary", "backup"), now=T0)

    assert sel.status is SelectionStatus.SELECTED
    assert sel.provider_name == "primary"
    assert sel.switched is False
    assert sel.recovered_after_retry is True
    assert sel.retries_used == 2  # recovered on the 3rd probe (2 retries)
    assert hook.calls == []


# --- R4.6: all providers unavailable -> escalate, stay available ------------
def test_all_unavailable_escalates_via_recovery_hook():
    health = ScriptedHealth({"primary": False, "backup": False})
    coord, hook = _coordinator(health)
    sel = coord.select("task-1", _pool("primary", "backup"), now=T0)

    assert sel.status is SelectionStatus.ESCALATED
    assert sel.provider is None
    assert sel.provider_name == ""
    # escalation went through the recovery strategy's hook exactly once (task 8)
    assert len(hook.calls) == 1
    assert sel.escalation_ref == "escalation-1"
    assert sel.recovery_outcome is not None
    assert sel.recovery_outcome.action is RecoveryAction.ESCALATE
    # both providers were exhausted (finite retries each) before escalation
    assert sel.retries_used == 2 * DEFAULT_MAX_RETRIES


def test_empty_pool_escalates_immediately():
    coord, hook = _coordinator(ScriptedHealth())
    sel = coord.select("task-1", ProviderPool(role=Role.EXECUTOR), now=T0)

    assert sel.status is SelectionStatus.ESCALATED
    assert sel.probes == ()
    assert len(hook.calls) == 1
    assert sel.escalation_ref == "escalation-1"


# --- R4.6: a crashing health_check must not crash the control plane ---------
def test_raising_health_check_treated_as_unavailable():
    class Exploding(FakeProviderAdapter):
        def health_check(self) -> ProviderHealth:  # type: ignore[override]
            raise RuntimeError("boom")

    boom = Exploding(name="boom")
    backup = FakeProviderAdapter(name="backup", available=True)
    # use the *default* safe health checker so the exception is caught here
    strategy = RecoveryStrategy(clock=lambda: T0)
    coord = ProviderFailoverCoordinator(strategy)
    pool = ProviderPool.of(Role.EXECUTOR, boom, backup)

    sel = coord.select("task-1", pool, now=T0)
    assert sel.status is SelectionStatus.SELECTED
    assert sel.provider_name == "backup"
    assert sel.switched is True


def test_safe_health_check_swallows_exceptions():
    class Exploding(FakeProviderAdapter):
        def health_check(self) -> ProviderHealth:  # type: ignore[override]
            raise RuntimeError("kaboom")

    health = safe_health_check(Exploding(name="x"))
    assert health.available is False
    assert "kaboom" in health.detail


# --- determinism ------------------------------------------------------------
def test_selection_is_deterministic():
    def run():
        health = ScriptedHealth({"primary": False, "backup": True})
        coord, _ = _coordinator(health)
        return coord.select("task-1", _pool("primary", "backup"), now=T0)

    a, b = run(), run()
    assert a.status == b.status
    assert a.provider_name == b.provider_name
    assert a.switched == b.switched
    assert a.retries_used == b.retries_used
    assert [(p.provider_name, p.available, p.attempt) for p in a.probes] == [
        (p.provider_name, p.available, p.attempt) for p in b.probes
    ]


# --- RuntimeGovernor integration (control plane entry point) ----------------
def test_governor_select_provider_switches_to_backup():
    gov = RuntimeGovernor(
        clock=lambda: T0,
        recovery_strategy=RecoveryStrategy(
            escalation_hook=RecordingEscalationHook(), clock=lambda: T0
        ),
    )
    gov.register_role_pool(
        Role.EXECUTOR,
        FakeProviderAdapter(name="primary", available=False),
        FakeProviderAdapter(name="backup", available=True),
    )

    sel = gov.select_provider_for_role("task-1", Role.EXECUTOR, now=T0)
    assert sel.status is SelectionStatus.SELECTED
    assert sel.provider_name == "backup"
    assert sel.switched is True
    # the governor also exposes the pooled providers by name to health checks
    assert gov.provider_health("primary").available is False
    assert gov.provider_health("backup").available is True


def test_governor_unregistered_role_escalates_without_crashing():
    gov = RuntimeGovernor(
        clock=lambda: T0,
        recovery_strategy=RecoveryStrategy(
            escalation_hook=RecordingEscalationHook(), clock=lambda: T0
        ),
    )
    sel = gov.select_provider_for_role("task-1", Role.VERIFIER, now=T0)
    assert sel.status is SelectionStatus.ESCALATED
    assert sel.escalation_ref == "escalation-1"
