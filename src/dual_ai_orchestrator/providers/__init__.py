"""Provider adapter layer.

The control plane depends only on the adapter abstraction, never on a concrete
provider SDK (R4.6 / R20.3 / R20.4). The canonical ``ProviderAdapter`` Protocol,
its support types and configuration-time capability validation are defined in
:mod:`dual_ai_orchestrator.providers.interface` (task 10.1). Concrete adapters
(Kiro CLI / OpenAI / Claude skeletons) arrive in task 10.2; a controllable fake
adapter is provided here so property tests and the fault-injection catalog have
a reusable, dependency-free backend.
"""

from dual_ai_orchestrator.providers.fake import (
    FakeCompletion,
    FakeProviderAdapter,
    ProviderUnavailableError,
)
from dual_ai_orchestrator.providers.interface import (
    ROLE_REQUIRED_CAPABILITIES,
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

__all__ = [
    # interface
    "Capability",
    "Role",
    "Prompt",
    "Completion",
    "ProviderHealth",
    "ProviderAdapter",
    "ROLE_REQUIRED_CAPABILITIES",
    "CapabilityValidationError",
    "required_capabilities_for",
    "missing_capabilities",
    "validate_capabilities",
    # fake backend
    "FakeCompletion",
    "FakeProviderAdapter",
    "ProviderUnavailableError",
]

# --- Concrete adapter skeletons (task 10.2, R20.1) ---------------------------
# These import lazily / probe for their SDK and never import a real provider SDK
# at module load time (R4.6 / R20.3 / R20.4), so importing this package is safe
# whether or not openai / anthropic / the kiro CLI are installed.
from dual_ai_orchestrator.providers._skeleton import ProviderNotWiredError
from dual_ai_orchestrator.providers.claude import ClaudeAdapter
from dual_ai_orchestrator.providers.kiro import KiroCliAdapter
from dual_ai_orchestrator.providers.openai import OpenAiAdapter

__all__ += [
    "ProviderNotWiredError",
    "KiroCliAdapter",
    "OpenAiAdapter",
    "ClaudeAdapter",
]

# --- Live OpenAI-compatible adapter (real backend, stdlib-only transport) ----
# Imports only the standard library for transport; safe to import unconditionally.
from dual_ai_orchestrator.providers.openai_compatible import (
    DEFAULT_OPENAI_COMPATIBLE_CAPABILITIES,
    OpenAICompatibleAdapter,
    ProviderInvocationError,
)

__all__ += [
    "OpenAICompatibleAdapter",
    "ProviderInvocationError",
    "DEFAULT_OPENAI_COMPATIBLE_CAPABILITIES",
]

# --- DeepSeek official API (OpenAI-compatible, cross-model-family) ----------
from dual_ai_orchestrator.providers.deepseek import (
    DEEPSEEK_BASE_URL,
    DEEPSEEK_DEFAULT_MODEL,
    load_deepseek_adapter,
)

__all__ += [
    "load_deepseek_adapter",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_DEFAULT_MODEL",
]
