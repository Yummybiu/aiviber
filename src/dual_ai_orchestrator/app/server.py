"""Optional local FastAPI control panel (spec task 23.3).

A thin HTTP facade over :class:`OrchestratorApp` for operators who prefer a web
panel to the CLI. FastAPI is an **optional** dependency (extra ``server``); this
module imports it lazily inside :func:`create_fastapi_app`, so importing the
module never requires FastAPI to be installed and the rest of the system stays
dependency-free.

.. warning::

   **SECURITY: no authentication, localhost only.** The MVP control panel ships
   with **no authentication, authorization or transport security**. Every
   endpoint runs with full operator privileges over the project's data and
   control surface. It MUST be bound to ``127.0.0.1`` (the default here) and
   MUST NOT be exposed to any untrusted network. Adding authentication / TLS /
   a reverse proxy is explicitly out of MVP scope (a P3/P4-class change). Do not
   deploy this as-is on a shared or public host.

Run with, e.g.::

    pip install "dual-ai-research-orchestrator[server]"
    uvicorn dual_ai_orchestrator.app.server:make_default_app --factory --host 127.0.0.1
"""

from __future__ import annotations

from typing import Any

from dual_ai_orchestrator.app.assembly import OrchestratorApp
from dual_ai_orchestrator.control_plane.permission_gate import ActionKind
from dual_ai_orchestrator.persistence.ledger_projection import LedgerType

__all__ = [
    "NO_AUTH_WARNING",
    "create_fastapi_app",
    "make_default_app",
]

#: The explicit, surfaced security caveat for the network-exposed entry point.
NO_AUTH_WARNING = (
    "MVP 控制面板:无任何鉴权(NO AUTHENTICATION)。只能绑定到本机 localhost(127.0.0.1),"
    "切勿暴露到不可信网络。鉴权 / TLS 不在 MVP 范围内。"
)


def create_fastapi_app(app: OrchestratorApp) -> Any:
    """Build a FastAPI application exposing the control-panel surface.

    FastAPI is imported lazily here so the dependency is required only when a
    server is actually wanted. Raises a clear :class:`RuntimeError` if FastAPI
    is not installed.

    Routes mirror the CLI: view the Run_Log and the four Ledger projections,
    start / stop / resume a session, gate a "not-doing" action (P3/P4
    force-escalate) and read the MVP metric snapshot. The panel performs no AI
    semantic judgement; it only routes to the deterministic assembly.
    """
    try:
        from fastapi import FastAPI, HTTPException
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without FastAPI
        raise RuntimeError(
            "未安装 FastAPI;请安装可选的 'server' 附加依赖:"
            "pip install 'dual-ai-research-orchestrator[server]'"
        ) from exc

    api = FastAPI(
        title="双 AI 研究编排器 · 本地控制面板(MVP)",
        description=NO_AUTH_WARNING,
        version="0.1.0",
    )

    @api.get("/health")
    def health() -> dict:
        return {
            "ok": True,
            "project_id": app.project_id,
            "components": sorted(app.wired_components().keys()),
            "security": NO_AUTH_WARNING,
        }

    @api.get("/ledgers")
    def ledgers() -> dict:
        out: dict[str, list[dict]] = {}
        for ledger, entries in app.view_ledgers().items():
            out[ledger.value] = [
                {
                    "event_id": e.event_id,
                    "event_type": e.event_type.value,
                    "task_id": e.task_id,
                    "created_at": e.created_at.isoformat(timespec="milliseconds"),
                }
                for e in entries
            ]
        return {"project_id": app.project_id, "ledgers": out}

    @api.get("/run-log/{session_id}")
    def run_log(session_id: str) -> dict:
        return {"session_id": session_id, "entries": app.view_run_log(session_id)}

    @api.post("/sessions")
    def start_session(session_id: str | None = None, iteration_limit: int | None = None) -> dict:
        result = app.start_work_session(
            session_id=session_id, iteration_limit=iteration_limit
        )
        if not result.ok:
            raise HTTPException(status_code=409, detail=result.message)
        return {
            "session_id": result.session.session_id,
            "active_role": result.active_role,
            "message": result.message,
        }

    @api.post("/sessions/{session_id}/stop")
    def stop_session(session_id: str) -> dict:
        result = app.stop_work_session(session_id)
        if not result.ok:
            raise HTTPException(status_code=409, detail=result.message)
        return {"session_id": session_id, "status": result.status, "message": result.message}

    @api.post("/sessions/{session_id}/resume")
    def resume_session(session_id: str) -> dict:
        result = app.resume_work_session(session_id)
        if not result.ok:
            raise HTTPException(status_code=409, detail=result.message)
        return {"session_id": session_id, "status": result.status, "message": result.message}

    @api.post("/gate/{kind}")
    def gate(kind: str, task_id: str | None = None) -> dict:
        try:
            action_kind = ActionKind(kind)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"未知的动作类型(unknown action kind):{kind!r}"
            ) from exc
        outcome = app.gate_not_doing_action(action_kind, task_id=task_id)
        return {
            "kind": action_kind.value,
            "level": outcome.verdict.level.value,
            "decision": outcome.verdict.decision,
            "control_plane_verdict": outcome.control_plane_verdict.value,
            "reason": outcome.verdict.reason,
        }

    @api.get("/metrics")
    def metrics() -> dict:
        snapshot = app.refresh_metrics_from_events()
        return {
            metric.value: {
                "value": mv.value,
                "numerator": mv.numerator,
                "denominator": mv.denominator,
                "requires_human_judgement": mv.requires_human_judgement,
            }
            for metric, mv in snapshot.items()
        }

    return api


def make_default_app() -> Any:  # pragma: no cover - convenience factory for uvicorn
    """Factory building a FastAPI app over an in-memory SAM2 instance.

    Convenience for ``uvicorn ... --factory``. Uses an in-memory database, so it
    is for local demo / smoke only. Binds nothing itself; the caller (uvicorn)
    decides the host - keep it on ``127.0.0.1`` per :data:`NO_AUTH_WARNING`.
    """
    from dual_ai_orchestrator.app.assembly import build_sam2_app
    from dual_ai_orchestrator.persistence.database import init_db

    conn = init_db(":memory:")
    app, _scenario = build_sam2_app(conn, persist=True)
    return create_fastapi_app(app)
