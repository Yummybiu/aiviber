"""freemodel.dev relay wiring: key loading + per-role adapter factories.

A thin convenience layer over :class:`OpenAICompatibleAdapter` for the
freemodel.dev OpenAI-compatible relay. It lives in the *providers* layer and
only produces adapters - it never imports the cognitive plane, so role wiring
(``configure_roles``) stays in the app layer.

Secret hygiene
--------------
Keys are read from the environment (``FREEMODEL_API_KEY`` /
``FREEMODEL_API_KEY_BACKUP``), optionally seeded from a git-ignored ``.env``
file via :func:`load_env_file`. Keys are never logged, never committed and never
written to the event stream. Do **not** hard-code keys in source.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dual_ai_orchestrator.providers.openai_compatible import OpenAICompatibleAdapter

__all__ = [
    "FREEMODEL_BASE_URL",
    "FreemodelConfig",
    "load_env_file",
    "load_freemodel_config",
    "make_adapter",
]

#: Default API root for the relay (OpenAI-compatible ``/v1``).
FREEMODEL_BASE_URL = "https://api.freemodel.dev/v1"

#: Default per-role model assignment. The relay currently exposes the GPT-5.x
#: family; we still pick *different* model versions per role so the Supervisor /
#: Verifier are not byte-identical to the Executor (cross-version independence;
#: a true cross-family Verifier is preferred when the relay offers one - R30.5).
DEFAULT_EXECUTOR_MODEL = "gpt-5.5"
DEFAULT_SUPERVISOR_MODEL = "gpt-5.4"
DEFAULT_VERIFIER_MODEL = "gpt-5.4-mini"


def load_env_file(path: str = ".env") -> None:
    """Seed ``os.environ`` from a simple ``KEY=VALUE`` ``.env`` file if present.

    Minimal, dependency-free parser (no python-dotenv): ignores blank lines and
    ``#`` comments, strips surrounding quotes, and does **not** overwrite a
    variable already set in the real environment. Missing file is a no-op.
    """
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


@dataclass(frozen=True)
class FreemodelConfig:
    """Resolved relay configuration (keys + base url + per-role models)."""

    api_key: str
    backup_api_key: str | None
    base_url: str = FREEMODEL_BASE_URL
    executor_model: str = DEFAULT_EXECUTOR_MODEL
    supervisor_model: str = DEFAULT_SUPERVISOR_MODEL
    verifier_model: str = DEFAULT_VERIFIER_MODEL


def load_freemodel_config(*, env_file: str | None = ".env") -> FreemodelConfig:
    """Resolve relay config from the environment (optionally seeding from .env).

    Raises
    ------
    RuntimeError
        If no ``FREEMODEL_API_KEY`` is available, with an actionable message.
    """
    if env_file:
        load_env_file(env_file)
    api_key = os.environ.get("FREEMODEL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未找到 FREEMODEL_API_KEY。请在环境变量或项目根目录的 .env 文件中设置 "
            "FREEMODEL_API_KEY=<你的密钥>(可选 FREEMODEL_API_KEY_BACKUP=<备用密钥>)。"
        )
    backup = os.environ.get("FREEMODEL_API_KEY_BACKUP", "").strip() or None
    base_url = os.environ.get("FREEMODEL_BASE_URL", FREEMODEL_BASE_URL).strip() or FREEMODEL_BASE_URL
    return FreemodelConfig(
        api_key=api_key,
        backup_api_key=backup,
        base_url=base_url,
        executor_model=os.environ.get("FREEMODEL_EXECUTOR_MODEL", DEFAULT_EXECUTOR_MODEL),
        supervisor_model=os.environ.get("FREEMODEL_SUPERVISOR_MODEL", DEFAULT_SUPERVISOR_MODEL),
        verifier_model=os.environ.get("FREEMODEL_VERIFIER_MODEL", DEFAULT_VERIFIER_MODEL),
    )


def make_adapter(
    cfg: FreemodelConfig,
    *,
    name: str,
    model: str,
    timeout: float = 60.0,
) -> OpenAICompatibleAdapter:
    """Build a live :class:`OpenAICompatibleAdapter` from a resolved config."""
    return OpenAICompatibleAdapter(
        name=name,
        model=model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        backup_api_key=cfg.backup_api_key,
        timeout=timeout,
    )
