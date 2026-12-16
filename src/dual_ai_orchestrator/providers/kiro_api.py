"""Kiro-API relay loader (OpenAI-compatible, tool-calling capable).

A local HTTP relay (default ``http://127.0.0.1:5580/v1``) exposing top-tier
models (claude-*, deepseek-*, glm-*, qwen3-*) with reliable function-calling.
Used as the **preferred** backend for the autonomous tool-using loop because the
public freemodel relay is flaky on tool requests for some models.

This is distinct from :mod:`dual_ai_orchestrator.providers.kiro` (the Kiro *CLI*
adapter skeleton); this module speaks the OpenAI-compatible HTTP protocol via
:class:`OpenAICompatibleAdapter`.

Configuration comes from the environment (seeded from ``.env``):

* ``KIRO_API_KEY``          — bearer key (required to enable this backend)
* ``KIRO_BASE_URL``         — default ``http://127.0.0.1:5580/v1``
* ``KIRO_EXECUTOR_MODEL``   — default ``claude-sonnet-4.6``
* ``KIRO_SUPERVISOR_MODEL`` — default ``deepseek-3.2`` (cross-family reviewer)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dual_ai_orchestrator.providers.freemodel import load_env_file
from dual_ai_orchestrator.providers.openai_compatible import OpenAICompatibleAdapter

__all__ = [
    "KIRO_DEFAULT_BASE_URL",
    "KIRO_DEFAULT_EXECUTOR_MODEL",
    "KIRO_DEFAULT_SUPERVISOR_MODEL",
    "KiroApiConfig",
    "kiro_api_available",
    "list_models",
    "load_kiro_api_config",
    "make_kiro_api_adapter",
]

KIRO_DEFAULT_BASE_URL = "http://127.0.0.1:5580/v1"
KIRO_DEFAULT_EXECUTOR_MODEL = "claude-sonnet-4.6"
KIRO_DEFAULT_SUPERVISOR_MODEL = "deepseek-3.2"


@dataclass(frozen=True)
class KiroApiConfig:
    api_key: str
    base_url: str = KIRO_DEFAULT_BASE_URL
    executor_model: str = KIRO_DEFAULT_EXECUTOR_MODEL
    supervisor_model: str = KIRO_DEFAULT_SUPERVISOR_MODEL


def kiro_api_available(*, env_file: str | None = ".env") -> bool:
    """Whether a Kiro API key is configured (so the backend can be used)."""
    if env_file:
        load_env_file(env_file)
    return bool(os.environ.get("KIRO_API_KEY", "").strip())


def load_kiro_api_config(*, env_file: str | None = ".env") -> KiroApiConfig:
    """Resolve the Kiro-API config from the environment.

    Raises
    ------
    RuntimeError
        If ``KIRO_API_KEY`` is not set.
    """
    if env_file:
        load_env_file(env_file)
    api_key = os.environ.get("KIRO_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未配置 KIRO_API_KEY。请在 .env 中设置 KIRO_API_KEY / KIRO_BASE_URL。"
        )
    return KiroApiConfig(
        api_key=api_key,
        base_url=os.environ.get("KIRO_BASE_URL", KIRO_DEFAULT_BASE_URL).strip()
        or KIRO_DEFAULT_BASE_URL,
        executor_model=os.environ.get(
            "KIRO_EXECUTOR_MODEL", KIRO_DEFAULT_EXECUTOR_MODEL
        ).strip()
        or KIRO_DEFAULT_EXECUTOR_MODEL,
        supervisor_model=os.environ.get(
            "KIRO_SUPERVISOR_MODEL", KIRO_DEFAULT_SUPERVISOR_MODEL
        ).strip()
        or KIRO_DEFAULT_SUPERVISOR_MODEL,
    )


def make_kiro_api_adapter(
    cfg: KiroApiConfig, *, name: str, model: str, timeout: float = 90.0
) -> OpenAICompatibleAdapter:
    """Build an :class:`OpenAICompatibleAdapter` pointed at the Kiro relay."""
    return OpenAICompatibleAdapter(
        name=name,
        model=model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        timeout=timeout,
    )


def list_models(cfg: KiroApiConfig, *, timeout: float = 15.0) -> list[dict]:
    """Fetch the relay's model list (``GET {base_url}/models``).

    Returns a list of ``{"id": str, "tool_call": bool}`` dicts (best-effort;
    missing fields default sensibly). Raises on transport/HTTP failure so the
    caller can surface a clear error.
    """
    import json
    import urllib.request

    url = cfg.base_url.rstrip("/") + "/models"
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {cfg.api_key}"}, method="GET"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    out: list[dict] = []
    for m in data.get("data", []):
        mid = m.get("id")
        if mid:
            out.append({"id": mid, "tool_call": bool(m.get("tool_call", True))})
    return out
