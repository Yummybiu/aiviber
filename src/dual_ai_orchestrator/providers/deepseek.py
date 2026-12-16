"""DeepSeek official API wiring (OpenAI-compatible).

DeepSeek's API speaks the OpenAI ``/chat/completions`` protocol, so it reuses
:class:`OpenAICompatibleAdapter` unchanged - only the base URL / key / model
differ. Pairing DeepSeek with the GPT-family relay gives a genuine
*cross-model-family* panel, which is exactly what the design wants for a
high-risk independent Verifier (R30.5).

Secret hygiene: the key is read from ``DEEPSEEK_API_KEY`` (optionally seeded from
a git-ignored ``.env`` via :func:`load_env_file`). It is never logged or
committed.
"""

from __future__ import annotations

import os

from dual_ai_orchestrator.providers.freemodel import load_env_file
from dual_ai_orchestrator.providers.openai_compatible import OpenAICompatibleAdapter

__all__ = ["DEEPSEEK_BASE_URL", "DEEPSEEK_DEFAULT_MODEL", "load_deepseek_adapter"]

#: DeepSeek API root (OpenAI-compatible; ``/chat/completions`` is appended).
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

#: Default DeepSeek model (the relay/account currently exposes the v4 family).
DEEPSEEK_DEFAULT_MODEL = "deepseek-v4-pro"


def load_deepseek_adapter(
    *,
    name: str = "deepseek",
    model: str | None = None,
    timeout: float = 90.0,
    env_file: str | None = ".env",
) -> OpenAICompatibleAdapter:
    """Build a live DeepSeek adapter from the environment / ``.env``.

    Raises
    ------
    RuntimeError
        If ``DEEPSEEK_API_KEY`` is not set, with an actionable Chinese message.
    """
    if env_file:
        load_env_file(env_file)
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未找到 DEEPSEEK_API_KEY。请在环境变量或项目根目录的 .env 文件中设置 "
            "DEEPSEEK_API_KEY=<你的密钥>。"
        )
    base_url = os.environ.get("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL).strip() or DEEPSEEK_BASE_URL
    model = model or os.environ.get("DEEPSEEK_MODEL", DEEPSEEK_DEFAULT_MODEL)
    return OpenAICompatibleAdapter(
        name=name,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
    )
