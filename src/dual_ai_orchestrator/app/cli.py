"""Lightweight local CLI control panel for the orchestrator (spec task 23.3).

A dependency-free :mod:`argparse` front end over :class:`OrchestratorApp`. It
exposes the MVP control-panel surface - bootstrap the SAM2 project + its
constitution, start / stop / resume a Work_Session, view the Run_Log and the
four Ledger projections, gate a "not-doing" action (P3/P4 force-escalate), and
submit / approve a constitution change - so an operator can drive the whole
system from a terminal without any server, network or extra dependency.

Output is JSON on stdout so it is both human-readable and machine-parseable;
:func:`run_cli` returns a process exit code (``0`` success, ``2`` for a
rejected / failed operation) and is directly unit-testable.

Persistence: pass ``--db PATH`` for a durable SQLite file so state survives
across invocations (the in-memory default lives only for one command and is
useful mainly for ``--help`` / smoke runs).

This entry point is **local-only**: it has no network surface and no
authentication (it runs as the invoking OS user). The optional FastAPI panel in
:mod:`dual_ai_orchestrator.app.server` carries the same no-auth caveat and must
be bound to localhost.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from dual_ai_orchestrator.app.assembly import AppConfig, OrchestratorApp, build_sam2_app
from dual_ai_orchestrator.common.models import Budget
from dual_ai_orchestrator.control_plane.permission_gate import ActionKind
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.ledger_projection import LedgerType
from dual_ai_orchestrator.persistence.project_repository import ProjectRepository
from dual_ai_orchestrator.persistence.constitution_repository import (
    ConstitutionRepository,
)

#: Permissive default budget for non-bootstrap commands (read / control paths do
#: not reserve budget; budget enforcement is configured at bootstrap time).
_DEFAULT_BUDGET = Budget(
    monthly_limit=1000.0, project_limit=10000.0, daily_limit=1000.0, hard_budget=10000.0
)


def _emit(payload: Any) -> None:
    """Print a JSON payload to stdout deterministically."""
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, default=str))


def _app_for(db: str, project_id: str) -> OrchestratorApp:
    """Build an :class:`OrchestratorApp` over ``db`` for an existing project."""
    conn = init_db(db)
    config = AppConfig(project_id=project_id, budget=_DEFAULT_BUDGET)
    return OrchestratorApp(conn, config)


# ----------------------------------------------------------------------
# command handlers (each returns an exit code)
# ----------------------------------------------------------------------
def _cmd_bootstrap_sam2(args: argparse.Namespace) -> int:
    """Init the DB and create the SAM2 Project + version-1 Constitution."""
    conn = init_db(args.db)
    app, scenario = build_sam2_app(conn, persist=True)
    _emit(
        {
            "ok": True,
            "command": "bootstrap-sam2",
            "project_id": scenario.project_id,
            "gpu_allowed": scenario.resource_constraints.allow_gpu,
            "components": sorted(app.wired_components().keys()),
        }
    )
    return 0


def _cmd_start_session(args: argparse.Namespace) -> int:
    app = _app_for(args.db, args.project)
    result = app.start_work_session(
        iteration_limit=args.iteration_limit, session_id=args.session
    )
    _emit(
        {
            "ok": result.ok,
            "command": "start-session",
            "session_id": result.session.session_id if result.session else None,
            "active_role": result.active_role,
            "message": result.message,
        }
    )
    return 0 if result.ok else 2


def _cmd_stop_session(args: argparse.Namespace) -> int:
    app = _app_for(args.db, args.project)
    result = app.stop_work_session(args.session)
    _emit(
        {
            "ok": result.ok,
            "command": "stop-session",
            "session_id": result.session_id,
            "status": result.status,
            "message": result.message,
        }
    )
    return 0 if result.ok else 2


def _cmd_resume_session(args: argparse.Namespace) -> int:
    app = _app_for(args.db, args.project)
    result = app.resume_work_session(args.session)
    _emit(
        {
            "ok": result.ok,
            "command": "resume-session",
            "session_id": result.session_id,
            "status": result.status,
            "message": result.message,
        }
    )
    return 0 if result.ok else 2


def _cmd_run_log(args: argparse.Namespace) -> int:
    app = _app_for(args.db, args.project)
    entries = app.view_run_log(args.session)
    _emit({"ok": True, "command": "run-log", "session_id": args.session, "entries": entries})
    return 0


def _cmd_ledgers(args: argparse.Namespace) -> int:
    app = _app_for(args.db, args.project)
    ledgers = app.view_ledgers()
    summary = {
        ledger.value: [
            {
                "event_id": e.event_id,
                "event_type": e.event_type.value,
                "task_id": e.task_id,
                "created_at": e.created_at.isoformat(timespec="milliseconds"),
            }
            for e in entries
        ]
        for ledger, entries in ledgers.items()
    }
    _emit({"ok": True, "command": "ledgers", "project_id": args.project, "ledgers": summary})
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    app = _app_for(args.db, args.project)
    try:
        kind = ActionKind(args.kind)
    except ValueError:
        _emit(
            {
                "ok": False,
                "command": "gate",
                "error": f"未知的动作类型(unknown action kind):{args.kind!r}",
                "valid_kinds": sorted(k.value for k in ActionKind),
            }
        )
        return 2
    outcome = app.gate_not_doing_action(kind, task_id=args.task)
    _emit(
        {
            "ok": True,
            "command": "gate",
            "kind": kind.value,
            "level": outcome.verdict.level.value,
            "decision": outcome.verdict.decision,
            "control_plane_verdict": outcome.control_plane_verdict.value,
            "reason": outcome.verdict.reason,
        }
    )
    return 0


def _cmd_metrics(args: argparse.Namespace) -> int:
    app = _app_for(args.db, args.project)
    snapshot = app.refresh_metrics_from_events()
    payload = {
        metric.value: {
            "value": mv.value,
            "numerator": mv.numerator,
            "denominator": mv.denominator,
            "requires_human_judgement": mv.requires_human_judgement,
        }
        for metric, mv in snapshot.items()
    }
    _emit({"ok": True, "command": "metrics", "project_id": args.project, "metrics": payload})
    return 0


def _cmd_resolve_incident(args: argparse.Namespace) -> int:
    app = _app_for(args.db, args.project)
    event = app.resolve_incident(args.incident_id, resolution=args.resolution)
    _emit(
        {
            "ok": True,
            "command": "resolve-incident",
            "incident_id": args.incident_id,
            "event_id": event.event_id,
        }
    )
    return 0


def _cmd_run_autonomous(args: argparse.Namespace) -> int:
    """Run the self-running cognitive loop on an existing project (real models).

    Wires the Executor (freemodel/GPT) and Supervisor (DeepSeek) into the
    :class:`AutonomousCycleDriver` and drives the work→supervise→decide loop:
    P0/P1/P2 are auto-decided, P3/P4 force-escalate to the human and pause the
    loop. Requires a bootstrapped Project + Constitution in ``--db`` and the
    relevant API keys; missing keys fail cleanly with exit code 2.
    """
    from dual_ai_orchestrator.cognitive_plane.autonomous_driver import (
        AutonomousCycleDriver,
    )
    from dual_ai_orchestrator.cognitive_plane.executor import ExecutorRole
    from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole

    conn = init_db(args.db)
    project = ProjectRepository(conn).get(args.project)
    constitution = ConstitutionRepository(conn).get_latest(args.project)
    if project is None or constitution is None:
        _emit(
            {
                "ok": False,
                "command": "run-autonomous",
                "error": (
                    f"项目或宪法不存在：{args.project}。请先 bootstrap 项目"
                    "（例如 bootstrap-sam2）再运行。"
                ),
            }
        )
        return 2

    # Build the two role adapters from real providers (executor=GPT relay,
    # supervisor=DeepSeek). configure_roles is intentionally bypassed so we do
    # not issue a network health-check at construction; failures surface when a
    # role is actually invoked below.
    try:
        from dual_ai_orchestrator.providers.deepseek import load_deepseek_adapter
        from dual_ai_orchestrator.providers.freemodel import (
            load_freemodel_config,
            make_adapter,
        )

        supervisor_adapter = load_deepseek_adapter()
        cfg = load_freemodel_config()
        executor_adapter = make_adapter(
            cfg, name="executor", model=args.executor_model, timeout=args.timeout
        )
    except RuntimeError as exc:  # missing key / config
        _emit({"ok": False, "command": "run-autonomous", "error": str(exc)})
        return 2

    config = AppConfig(project_id=args.project, budget=_DEFAULT_BUDGET)
    app = OrchestratorApp(conn, config)
    driver = AutonomousCycleDriver(
        app.orchestrator,
        executor_role=ExecutorRole(executor_adapter),
        supervisor_role=SupervisorRole(supervisor_adapter),
    )

    start = app.start_work_session(
        iteration_limit=args.iteration_limit, session_id=args.session
    )
    if not start.ok or start.session is None:
        _emit(
            {
                "ok": False,
                "command": "run-autonomous",
                "message": start.message,
            }
        )
        return 2

    try:
        result = driver.run(
            start.session, project, constitution, max_cycles=args.max_cycles
        )
    except Exception as exc:  # real-model / network failure mid-loop
        _emit({"ok": False, "command": "run-autonomous", "error": str(exc)})
        return 2

    _emit(
        {
            "ok": not result.escalated,
            "command": "run-autonomous",
            "project_id": args.project,
            "session_id": result.session.session_id,
            "completed_cycles": result.session.completed_cycles,
            "status": result.session.status,
            "escalated": result.escalated,
            "escalation_reason": result.escalation_reason,
            "cycles": [
                {
                    "seq": c.seq,
                    "kind": c.kind,
                    "triage": c.triage.value if c.triage else None,
                    "permission_level": c.permission_level,
                    "summary": c.summary,
                    "escalated": c.escalated,
                }
                for c in result.cycles
            ],
        }
    )
    return 0


def _cmd_live_check(args: argparse.Namespace) -> int:
    """Probe the live freemodel.dev relay once per role (real network calls)."""
    from dual_ai_orchestrator.app.live import live_check

    try:
        results = live_check(timeout=args.timeout)
    except RuntimeError as exc:  # missing key / config
        _emit({"ok": False, "command": "live-check", "error": str(exc)})
        return 2
    payload = [
        {"role": r.role, "model": r.model, "ok": r.ok, "sample": r.sample, "detail": r.detail}
        for r in results
    ]
    all_ok = all(r.ok for r in results)
    _emit({"ok": all_ok, "command": "live-check", "roles": payload})
    return 0 if all_ok else 2


def _cmd_discuss(args: argparse.Namespace) -> int:
    """Run a real cross-family multi-AI roundtable discussion on a topic."""
    from dual_ai_orchestrator.app.discussion import (
        build_default_panel,
        run_discussion,
        transcript_to_markdown,
    )

    try:
        panel = build_default_panel(timeout=args.timeout)
    except RuntimeError as exc:  # missing key / config
        _emit({"ok": False, "command": "discuss", "error": str(exc)})
        return 2

    turns = run_discussion(args.topic, panel=panel, rounds=args.rounds, on_turn=_print_turn)
    markdown = transcript_to_markdown(args.topic, turns)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(markdown)

    any_error = any(t.error for t in turns)
    return 0 if not any_error else 2


def _print_turn(turn) -> None:
    """Stream a single discussion turn to stdout as soon as it is produced."""
    sep = "=" * 60
    body = turn.text if not turn.error else f"（调用失败:{turn.error}）"
    print(f"\n{sep}\n【{turn.speaker}】（{turn.model}）\n{sep}\n{body}", flush=True)


def _cmd_discuss_web(args: argparse.Namespace) -> int:
    """Launch the local web panel: live, turn-by-turn, and you can join in."""
    from dual_ai_orchestrator.app.discussion_web import serve

    serve(host=args.host, port=args.port, initial_topic=args.topic or "")
    return 0


# ----------------------------------------------------------------------
# parser
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (deterministic, dependency-free)."""
    parser = argparse.ArgumentParser(
        prog="dual-ai-orchestrator",
        description=(
            "双 AI 研究编排器 · 本地控制面板(MVP)。"
            "以当前操作系统用户身份运行,无任何鉴权;请勿将底层数据库或任何衍生服务暴露到网络。"
        ),
    )
    parser.add_argument(
        "--db",
        default=":memory:",
        help="SQLite 数据库路径(用文件路径可持久化状态;默认内存库,仅单次命令有效)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("bootstrap-sam2", help="初始化数据库 + 创建 SAM2 项目与项目宪法")
    p.set_defaults(func=_cmd_bootstrap_sam2)

    p = sub.add_parser("start-session", help="启动一个 Work_Session 工作会话(Executor 为活动角色)")
    p.add_argument("--project", required=True)
    p.add_argument("--session", default=None, help="可选:显式指定会话 id")
    p.add_argument("--iteration-limit", type=int, default=None)
    p.set_defaults(func=_cmd_start_session)

    p = sub.add_parser("stop-session", help="在 Cycle 边界处停止一个运行中的 Work_Session")
    p.add_argument("--project", required=True)
    p.add_argument("--session", required=True)
    p.set_defaults(func=_cmd_stop_session)

    p = sub.add_parser("resume-session", help="恢复一个已暂停的 Work_Session")
    p.add_argument("--project", required=True)
    p.add_argument("--session", required=True)
    p.set_defaults(func=_cmd_resume_session)

    p = sub.add_parser("run-log", help="查看某个会话的 Run_Log(运行日志)")
    p.add_argument("--project", required=True)
    p.add_argument("--session", required=True)
    p.set_defaults(func=_cmd_run_log)

    p = sub.add_parser("ledgers", help="查看某个项目的四类账本投影(Ledger)")
    p.add_argument("--project", required=True)
    p.set_defaults(func=_cmd_ledgers)

    p = sub.add_parser("gate", help="把一个(不该做的)动作送 Permission_Gate 权限门裁定")
    p.add_argument("--project", required=True)
    p.add_argument("--kind", required=True, help="ActionKind 取值(例如 PAPER_SUBMISSION)")
    p.add_argument("--task", default=None)
    p.set_defaults(func=_cmd_gate)

    p = sub.add_parser("metrics", help="把事件流折算成 MVP 指标快照")
    p.add_argument("--project", required=True)
    p.set_defaults(func=_cmd_metrics)

    p = sub.add_parser("resolve-incident", help="将某个 Incident(事件单)标记为已解决")
    p.add_argument("--project", required=True)
    p.add_argument("--incident-id", required=True, dest="incident_id")
    p.add_argument("--resolution", default="")
    p.set_defaults(func=_cmd_resolve_incident)

    p = sub.add_parser(
        "run-autonomous",
        help="自主运行认知循环(Executor↔Supervisor 自动决策;P3/P4 强制升级暂停)",
    )
    p.add_argument("--project", required=True, help="已 bootstrap 的项目 id")
    p.add_argument("--session", default=None, help="可选:显式指定会话 id")
    p.add_argument("--iteration-limit", type=int, default=5, help="会话迭代上限")
    p.add_argument("--max-cycles", type=int, default=5, help="本次最多运行多少 Cycle")
    p.add_argument(
        "--executor-model", default="gpt-4o-mini", help="执行者模型名(freemodel relay)"
    )
    p.add_argument("--timeout", type=float, default=90.0, help="每次请求超时秒数")
    p.set_defaults(func=_cmd_run_autonomous)

    p = sub.add_parser(
        "live-check", help="实时探测 freemodel.dev 中转站连通性(每个角色真实调用一次)"
    )
    p.add_argument("--timeout", type=float, default=60.0, help="每次请求超时秒数")
    p.set_defaults(func=_cmd_live_check)

    p = sub.add_parser(
        "discuss", help="跨模型族多 AI 圆桌讨论(GPT 提案 / DeepSeek 批判 / GPT 复核)"
    )
    p.add_argument("--topic", required=True, help="讨论主题(论文主线)")
    p.add_argument("--rounds", type=int, default=2, help="提案者↔怀疑型PI 的批判轮数")
    p.add_argument("--timeout", type=float, default=90.0, help="每次请求超时秒数")
    p.add_argument("--out", default=None, help="可选:把讨论记录另存为 Markdown 文件路径")
    p.set_defaults(func=_cmd_discuss)

    p = sub.add_parser(
        "discuss-web", help="启动本地可视化讨论面板(实时逐轮显示,可随时插话参与)"
    )
    p.add_argument("--topic", default=None, help="可选:预填并自动开始的讨论主题")
    p.add_argument("--host", default="127.0.0.1", help="绑定地址(默认仅本机)")
    p.add_argument("--port", type=int, default=8732, help="端口(默认 8732)")
    p.set_defaults(func=_cmd_discuss_web)

    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` and dispatch to the matching command. Returns an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def main() -> None:  # pragma: no cover - thin process entry point
    """Console-script entry point."""
    sys.exit(run_cli())


if __name__ == "__main__":  # pragma: no cover
    main()
