"""Controllable, deterministic fake / mock provider adapter.

Scaffolded in task 1.1; aligned to the canonical ``ProviderAdapter`` Protocol in
task 10.1. It provides a deterministic, dependency-free fake backend that
property tests and the fault-injection catalog can reuse:

* scripted responses (deterministic, repeatable across 100+ Hypothesis runs);
* a call recorder (to assert "external effect executed at most once", etc.);
* simple fault-injection hooks (unavailable / raise on N-th call);
* configurable advertised :class:`Capability` set for configuration-time
  capability validation (R20.5 / R3.6).

It implements :class:`~dual_ai_orchestrator.providers.interface.ProviderAdapter`
structurally and deliberately avoids importing any real provider SDK.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dual_ai_orchestrator.providers.interface import (
    Capability,
    Completion,
    ProviderHealth,
    Prompt,
    Role,
)

# Backwards-compatible alias: earlier scaffolding referred to ``FakeCompletion``.
FakeCompletion = Completion


class ProviderUnavailableError(RuntimeError):
    """Raised by :class:`FakeProviderAdapter` when configured to be unavailable.

    Used by the fault-injection catalog (``provider_unavailable``) in later
    property and integration tests.
    """


@dataclass
class FakeProviderAdapter:
    """A controllable, deterministic fake model backend.

    Parameters
    ----------
    name:
        Adapter name (defaults to ``"fake"``).
    scripted_responses:
        Ordered text responses returned by successive :meth:`invoke` calls. When
        exhausted, an empty string is returned (deterministic, never random).
    available:
        When ``False``, :meth:`invoke` / :meth:`health_check` model an outage.
    fail_on_calls:
        1-indexed call numbers on which :meth:`invoke` raises
        :class:`ProviderUnavailableError` (for fault injection).
    provided_capabilities:
        :class:`Capability` tokens advertised for configuration-time validation.
        Defaults to a fully-capable backend (serves any role).
    """

    name: str = "fake"
    scripted_responses: list[str] = field(default_factory=list)
    available: bool = True
    fail_on_calls: frozenset[int] = field(default_factory=frozenset)
    provided_capabilities: frozenset[Capability] = field(
        default_factory=lambda: frozenset(Capability)
    )
    calls: list[dict[str, Any]] = field(default_factory=list, init=False)

    # -- capability negotiation (R20.5 / R3.6) --------------------------------
    def capabilities(self) -> set[Capability]:
        return set(self.provided_capabilities)

    # -- core invocation ------------------------------------------------------
    def invoke(
        self,
        role: Role | str,
        prompt: Prompt | str,
        *,
        stateless: bool = False,
    ) -> Completion:
        call_index = len(self.calls) + 1
        self.calls.append({"role": role, "prompt": prompt, "stateless": stateless})
        if not self.available or call_index in self.fail_on_calls:
            raise ProviderUnavailableError(
                f"fake provider '{self.name}' unavailable on call {call_index}"
            )
        idx = call_index - 1
        text = self.scripted_responses[idx] if idx < len(self.scripted_responses) else ""
        return Completion(
            role=Role(role) if isinstance(role, str) else role,
            text=text,
            stateless=stateless,
            provider_name=self.name,
        )

    # -- health / introspection ----------------------------------------------
    def health_check(self) -> ProviderHealth:
        return ProviderHealth(available=self.available)

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def reset(self) -> None:
        """Clear recorded calls (handy between Hypothesis examples)."""
        self.calls.clear()
