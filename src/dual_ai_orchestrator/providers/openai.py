"""OpenAI API provider adapter skeleton (task 10.2, R20.1 / R20.2).

Implements the :class:`~dual_ai_orchestrator.providers.interface.ProviderAdapter`
Protocol so a role can be bound to the OpenAI backend and pass
configuration-time capability validation (R20.5). The real API transport is not
wired here — :meth:`invoke` raises :class:`ProviderNotWiredError`.

The ``openai`` SDK is **never imported at module load time**: ``health_check``
probes for it with ``importlib.util.find_spec`` (no execution, no side effects),
and a real ``import openai`` is deferred to inside :meth:`invoke` behind a
``try/except ImportError`` guard (R4.6 / R20.3 / R20.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dual_ai_orchestrator.providers._skeleton import ProviderNotWiredError, sdk_installed
from dual_ai_orchestrator.providers.interface import (
    Capability,
    Completion,
    ProviderHealth,
    Prompt,
    Role,
)

#: The SDK module the wired implementation would import (inside ``invoke``).
OPENAI_SDK_MODULE = "openai"

#: Default capabilities advertised by the OpenAI backend (skeleton defaults).
DEFAULT_OPENAI_CAPABILITIES: frozenset[Capability] = frozenset(
    {
        Capability.LONG_CONTEXT,
        Capability.STATELESS_SESSION,
        Capability.TOOL_USE,
        Capability.STRUCTURED_OUTPUT,
        Capability.VISION,
    }
)


@dataclass
class OpenAiAdapter:
    """Skeleton adapter binding a role to the OpenAI API backend (R20.1)."""

    name: str = "openai"
    model: str = "gpt-4o"
    provided_capabilities: frozenset[Capability] = field(
        default_factory=lambda: DEFAULT_OPENAI_CAPABILITIES
    )

    def capabilities(self) -> set[Capability]:
        """R20.5 advertised capabilities for configuration-time validation."""
        return set(self.provided_capabilities)

    def invoke(
        self,
        role: Role | str,
        prompt: Prompt | str,
        *,
        stateless: bool = False,
    ) -> Completion:
        """R20.2 map a unified role call onto the OpenAI API (not yet wired).

        A real implementation would ``import openai`` here (deferred so module
        import never depends on the SDK) and translate ``prompt`` into a chat
        completion request.
        """
        raise ProviderNotWiredError(
            f"{self.name}: real OpenAI API transport is not wired (task 10.2 skeleton)"
        )

    def health_check(self) -> ProviderHealth:
        """R20.4 report availability based on whether the SDK is installed.

        Uses ``find_spec`` so the SDK is never actually loaded into the control
        plane. The detail records that this is a skeleton.
        """
        installed = sdk_installed(OPENAI_SDK_MODULE)
        return ProviderHealth(
            available=installed,
            detail=(
                "openai SDK installed (skeleton: invoke not wired)"
                if installed
                else "openai SDK not installed"
            ),
        )
