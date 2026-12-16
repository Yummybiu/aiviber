"""Live backend wiring: bind the three roles to the freemodel.dev relay.

This app-layer module connects the *real* :class:`OpenAICompatibleAdapter`
backends (built in :mod:`dual_ai_orchestrator.providers.freemodel`) to the three
AI roles through the canonical :func:`configure_roles` validator, and offers a
:func:`live_check` connectivity self-test that actually calls each role once.

It is intentionally separate from the deterministic assembly / fake-adapter
paths: nothing here runs during the offline test suite, and importing the module
never makes a network call (keys are resolved and calls are made only when the
functions are invoked).
"""

from __future__ import annotations

from dataclasses import dataclass

from dual_ai_orchestrator.cognitive_plane.roles import ConfiguredRoles, configure_roles
from dual_ai_orchestrator.providers.freemodel import (
    FreemodelConfig,
    load_freemodel_config,
    make_adapter,
)
from dual_ai_orchestrator.providers.interface import Prompt, Role

__all__ = [
    "build_freemodel_roles",
    "live_check",
    "LiveCheckResult",
]


def build_freemodel_roles(
    cfg: FreemodelConfig | None = None,
    *,
    timeout: float = 60.0,
) -> ConfiguredRoles:
    """Validate + bind the three roles to live freemodel.dev backends.

    Performs configuration-time capability + availability validation (R3.6):
    each role's adapter is health-checked (a real ``/models`` probe), so an
    unreachable relay or a rejected key aborts startup with an actionable error.
    """
    cfg = cfg or load_freemodel_config()
    executor = make_adapter(cfg, name="freemodel-executor", model=cfg.executor_model, timeout=timeout)
    supervisor = make_adapter(
        cfg, name="freemodel-supervisor", model=cfg.supervisor_model, timeout=timeout
    )
    verifier = make_adapter(
        cfg, name="freemodel-verifier", model=cfg.verifier_model, timeout=timeout
    )
    return configure_roles(executor=executor, supervisor=supervisor, verifier=verifier)


@dataclass(frozen=True)
class LiveCheckResult:
    """Outcome of a single role's live connectivity probe."""

    role: str
    model: str
    ok: bool
    sample: str
    detail: str = ""


def live_check(cfg: FreemodelConfig | None = None, *, timeout: float = 60.0) -> list[LiveCheckResult]:
    """Call each role's live backend once and report connectivity.

    Sends a trivial Chinese prompt per role and returns a per-role result with a
    short sample of the model's reply. Never raises for a per-role failure - it
    captures the error in :attr:`LiveCheckResult.detail` so the caller can render
    a full report. Resolves keys from the environment / ``.env``.
    """
    cfg = cfg or load_freemodel_config()
    probes = [
        (Role.EXECUTOR, "freemodel-executor", cfg.executor_model),
        (Role.SUPERVISOR, "freemodel-supervisor", cfg.supervisor_model),
        (Role.VERIFIER, "freemodel-verifier", cfg.verifier_model),
    ]
    results: list[LiveCheckResult] = []
    for role, name, model in probes:
        adapter = make_adapter(cfg, name=name, model=model, timeout=timeout)
        try:
            completion = adapter.invoke(
                role,
                Prompt(
                    system="你是一个测试探针,请用中文极简回答。",
                    user="请只回复:连通成功。",
                ),
                stateless=(role is Role.VERIFIER),
            )
            text = (completion.text or "").strip()
            results.append(
                LiveCheckResult(role=role.value, model=model, ok=bool(text), sample=text[:80])
            )
        except Exception as exc:  # noqa: BLE001 - report, never crash the probe
            results.append(
                LiveCheckResult(role=role.value, model=model, ok=False, sample="", detail=str(exc))
            )
    return results
