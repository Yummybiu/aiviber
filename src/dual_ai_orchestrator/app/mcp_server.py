"""AiViber IDE Decision Bridge — MCP Server（stdio 传输入口）。

把 AiViber 的决策委托能力通过标准 Model Context Protocol 暴露给 IDE Agent
（Kiro IDE / VSCode Claude Code 插件）。IDE Agent 在遇到本该问用户的决策点时，
转而调用本服务器的工具，由 AiViber 的确定性 PermissionGate（P0–P4 分级）+ 真实
DeepSeek Supervisor 共同裁定：

* P0/P1/P2 低风险 → 自动决策（AUTO_DECIDE）或要求补证据（REQUEST_EVIDENCE）
* P3/P4 高风险 / 不可逆 → 强制升级给用户（ESCALATE_HUMAN），AI 不可覆盖

启动方式::

    python -m dual_ai_orchestrator.app.mcp_server

本进程与现有 Web 面板（``unified_web.py``，8732 端口）完全独立。

设计来源：``.kiro/specs/aiviber-ide-decision-bridge/design.md``。

安全说明：本服务器以 stdio 传输运行，由 IDE 以子进程方式拉起，不监听任何网络端口，
因此无网络鉴权面。所有 P3/P4 强制升级护栏由已有 ``resolve_triage_for_action()`` 的
层一确定性逻辑保证（R31.8：AI 无法覆盖权限裁定）。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import uuid
from pathlib import Path

from dual_ai_orchestrator.app.assembly import AppConfig, OrchestratorApp, build_app
from dual_ai_orchestrator.cognitive_plane.action_classifier import (
    classify_action_kind as _classify_action_kind,
)
from dual_ai_orchestrator.cognitive_plane.roles import RoleOutputError
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.common.models import (
    Budget,
    DecisionRequest,
    Option,
    Project,
    ProjectConstitution,
    Triage,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationCategory,
    EscalationContext,
    IncidentOptionSet,
)
from dual_ai_orchestrator.control_plane.permission_gate import (
    Action,
    ActionKind,
    classify_permission_level,
)
from dual_ai_orchestrator.common.models import CheckpointRef, PermissionLevel
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.ledger_projection import LedgerType
from dual_ai_orchestrator.persistence.project_repository import ProjectRepository
from dual_ai_orchestrator.persistence.constitution_repository import (
    ConstitutionRepository,
)

__all__ = [
    "DB_PATH",
    "SERVER_NAME",
    "AppRegistry",
    "build_mcp_server",
    "handle_request_decision",
    "handle_list_pending_incidents",
    "handle_resolve_incident",
    "main",
]

#: Default on-disk database (durable; WAL). Override via AIVIBER_MCP_DB env var.
DB_PATH = Path("aiviber.db")

#: MCP server advertised name.
SERVER_NAME = "aiviber-decision-bridge"

# Error codes (design.md "MCP 错误响应").
ERR_PROJECT_NOT_FOUND = "PROJECT_NOT_FOUND"
ERR_INVALID_OPTIONS = "INVALID_OPTIONS"
ERR_INVALID_INPUT = "INVALID_INPUT"
ERR_INCIDENT_NOT_FOUND = "INCIDENT_NOT_FOUND_OR_ALREADY_RESOLVED"
ERR_SUPERVISOR_FAILED = "SUPERVISOR_DECISION_FAILED"


# ---------------------------------------------------------------------------
# Multi-project isolation (需求 5)
# ---------------------------------------------------------------------------
class AppRegistry:
    """按 ``project_id`` 懒加载并缓存 :class:`OrchestratorApp` 实例（需求 5）。

    每个 ``project_id`` 对应独立的 :class:`OrchestratorApp` 实例，共享同一个
    SQLite 连接；多项目隔离依赖 ``OrchestratorApp`` 内部所有查询均按 ``project_id``
    分区。可选注入一个共享的 :class:`SupervisorRole`（真实 DeepSeek 后端），供
    ``request_decision`` 调用。
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        supervisor: SupervisorRole | None = None,
    ) -> None:
        self._conn = conn
        self._supervisor = supervisor
        self._cache: dict[str, OrchestratorApp] = {}
        self._project_repo = ProjectRepository(conn)
        self._constitution_repo = ConstitutionRepository(conn)

    def get(self, project_id: str) -> OrchestratorApp:
        """获取（或懒加载）``project_id`` 对应的 OrchestratorApp 实例。"""
        app = self._cache.get(project_id)
        if app is None:
            config = AppConfig(
                project_id=project_id,
                # MCP 工具调用阶段预算仅用于初始化 CostSentinel；实际预算由项目
                # Constitution / Budget 管理。此处置零不影响 P0–P4 分级护栏。
                budget=Budget(
                    monthly_limit=0.0,
                    project_limit=0.0,
                    daily_limit=0.0,
                    hard_budget=0.0,
                ),
            )
            app = build_app(self._conn, config)
            self._cache[project_id] = app
        return app

    def project_exists(self, project_id: str) -> bool:
        """检查项目是否已在数据库中存在（需求 2.7）。"""
        return self._project_repo.exists(project_id)

    def get_project(self, project_id: str) -> Project | None:
        """读取 Project 记录。"""
        return self._project_repo.get(project_id)

    def get_constitution(self, project_id: str) -> ProjectConstitution | None:
        """读取最新版本的 Project_Constitution。"""
        return self._constitution_repo.get_latest(project_id)

    @property
    def supervisor(self) -> SupervisorRole | None:
        """共享的真实 Supervisor 角色（未配置时为 None）。"""
        return self._supervisor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def mcp_error(error_code: str, message: str) -> list:
    """构造标准化 MCP 错误响应（需求 2.7/2.8/2.9/3.5/4.4/4.5）。"""
    from mcp.types import TextContent

    return [
        TextContent(
            type="text",
            text=json.dumps({"error": error_code, "message": message}, ensure_ascii=False),
        )
    ]


def mcp_ok(payload: dict) -> list:
    """构造标准化 MCP 成功响应。"""
    from mcp.types import TextContent

    return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))]


def _is_blank(value: object) -> bool:
    """True iff ``value`` 不是非空白字符串。"""
    return not isinstance(value, str) or not value.strip()


#: 关键词 → ActionKind 映射已抽到 cognitive_plane.action_classifier，本模块复用
#: 其 ``classify_action_kind``（导入时别名为 ``_classify_action_kind``，保持向后兼容）。


def _call_supervisor(
    supervisor: SupervisorRole,
    decision_request: DecisionRequest,
    project: Project,
    constitution: ProjectConstitution,):
    """调用真实 DeepSeek Supervisor，产出结构化 SupervisorDecision。

    解析 / 校验失败时抛 :class:`RoleOutputError`，由调用方捕获返回 MCP 错误响应。
    """
    return supervisor.decide(decision_request, project, constitution)


#: 当 IDE Agent 未提供某个软上下文字段时的诚实占位（区别于"已知为空"）。
_NOT_PROVIDED = "(IDE Agent 未提供)"


def _normalize_evidence_per_option(
    raw: object, option_count: int
) -> dict[str, str]:
    """把调用方提供的 evidence 归一化为 ``{option_index: evidence}``。

    接受三种形态，缺失/越界一律落 :data:`_NOT_PROVIDED`，绝不静默丢证据：

    * 与 ``options`` 等长的数组（按下标对齐）；
    * 以下标字符串为键的对象（``{"0": "...", "1": "..."}``）；
    * ``None`` / 其它 → 全部 ``_NOT_PROVIDED``。
    """
    result = {str(i): _NOT_PROVIDED for i in range(option_count)}
    if isinstance(raw, list):
        for i, ev in enumerate(raw):
            if i < option_count and isinstance(ev, str) and ev.strip():
                result[str(i)] = ev
    elif isinstance(raw, dict):
        for key, ev in raw.items():
            skey = str(key)
            if skey in result and isinstance(ev, str) and ev.strip():
                result[skey] = ev
    return result


def _build_decision_request(
    context: str,
    decision_to_make: str,
    options: list[str],
    *,
    completed: str | None = None,
    evidence_per_option: object = None,
    cost_and_duration: str | None = None,
    reversibility: str | None = None,
    main_uncertainty: str | None = None,
    recommended_choice: str | None = None,
    if_postponed: str | None = None,
) -> DecisionRequest:
    """把 MCP 工具入参构造为结构化 :class:`DecisionRequest`（需求 2.2）。

    关键修复：决策上下文（每个选项的证据、代价/工期、可逆性、主要不确定性、
    推荐选项、若推迟会怎样）由 IDE Agent 选传。**有则透传给 Supervisor（DeepSeek），
    无则诚实标注"未提供"**——绝不再用空串伪装成"已知为空"，避免审查者在信息缺失时
    误以为掌握了全貌而做出低质量决策（证据防火墙只过滤叙事，不该过滤决策必需的事实）。
    """

    def _soft(value: str | None) -> str:
        return value if isinstance(value, str) and value.strip() else _NOT_PROVIDED

    return DecisionRequest(
        current_objective=context,
        completed=_soft(completed),
        decision_to_make=decision_to_make,
        options=[
            Option(option_id=str(i), description=opt) for i, opt in enumerate(options)
        ],
        evidence_per_option=_normalize_evidence_per_option(
            evidence_per_option, len(options)
        ),
        cost_and_duration=_soft(cost_and_duration),
        reversibility=_soft(reversibility),
        main_uncertainty=_soft(main_uncertainty),
        recommended_choice=_soft(recommended_choice),
        if_postponed=_soft(if_postponed),
    )


#: 权限级别 → 升级类别（用于 ESCALATE_HUMAN 时构造 EscalationContext）。
_LEVEL_TO_CATEGORY: dict[PermissionLevel, EscalationCategory] = {
    PermissionLevel.P4: EscalationCategory.PERMISSION_P4_IRREVERSIBLE,
    PermissionLevel.P3: EscalationCategory.PERMISSION_P3_DIRECTION,
}


def _build_escalation_context(
    project_id: str, action: Action, decision_to_make: str
) -> EscalationContext:
    """为 ESCALATE_HUMAN 分支构造去重升级上下文（需求 2.5）。"""
    level = classify_permission_level(action)
    category = _LEVEL_TO_CATEGORY.get(level, EscalationCategory.OPERATIONAL_FAULT)
    # cause_signature：稳定标识根因（action.kind + 目标），排除 attempt_id / 时间戳。
    cause_signature = f"{action.kind.value}:{decision_to_make[:120]}"
    safe_point = CheckpointRef(
        checkpoint_id=f"ide-{action.action_id}",
        session_id=f"ide-session-{project_id}",
        cycle_seq=0,
    )
    return EscalationContext(
        project_id=project_id,
        task_id=action.action_id,
        failure_category=f"permission_{level.value}",
        what_happened=f"IDE Agent 请求决策需要人工确认：{decision_to_make}",
        what_completed="IDE Agent 已提交结构化 Decision_Request。",
        irreversible_occurred=level is PermissionLevel.P4,
        system_status="paused_awaiting_human",
        suggested_human_action=(
            f"请确认是否执行该 {level.value} 级操作：{decision_to_make}"
        ),
        safe_resume_point=safe_point,
        option_set=IncidentOptionSet.MVP,
        escalation_category=category,
        cause_signature=cause_signature,
    )


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------
def handle_request_decision(registry: AppRegistry, arguments: dict) -> list:
    """``request_decision`` 工具处理器（需求 2 / 6）。

    流程：输入校验 → 构造 DecisionRequest → 分类 Action → （P3/P4 跳过 AI，否则
    调真实 Supervisor）→ ``resolve_triage`` 两层裁决 → 三路响应。
    """
    project_id = arguments.get("project_id")
    context = arguments.get("context")
    decision_to_make = arguments.get("decision_to_make")
    options = arguments.get("options")

    # --- 输入校验 ------------------------------------------------------------
    if _is_blank(project_id):
        return mcp_error(ERR_INVALID_INPUT, "project_id 必须为非空字符串")
    if _is_blank(context):
        return mcp_error(ERR_INVALID_INPUT, "context 必须为非空字符串")
    if _is_blank(decision_to_make):
        return mcp_error(ERR_INVALID_INPUT, "decision_to_make 必须为非空字符串")
    if not isinstance(options, list) or len(options) < 2:
        return mcp_error(ERR_INVALID_OPTIONS, "options 必须为至少包含两个选项的列表")
    if any(_is_blank(opt) for opt in options):
        return mcp_error(ERR_INVALID_OPTIONS, "options 中每个选项必须为非空字符串")

    if not registry.project_exists(project_id):
        return mcp_error(
            ERR_PROJECT_NOT_FOUND, f"项目不存在：{project_id}（请先在 AiViber 中创建项目）"
        )

    app = registry.get(project_id)
    project = registry.get_project(project_id)
    constitution = registry.get_constitution(project_id)
    if project is None or constitution is None:
        return mcp_error(
            ERR_PROJECT_NOT_FOUND,
            f"项目 {project_id} 缺少 Project 或 Constitution 记录",
        )

    decision_request = _build_decision_request(
        context,
        decision_to_make,
        options,
        completed=arguments.get("completed"),
        evidence_per_option=arguments.get("evidence_per_option"),
        cost_and_duration=arguments.get("cost_and_duration"),
        reversibility=arguments.get("reversibility"),
        main_uncertainty=arguments.get("main_uncertainty"),
        recommended_choice=arguments.get("recommended_choice"),
        if_postponed=arguments.get("if_postponed"),
    )
    action = Action(
        action_id=uuid.uuid4().hex,
        project_id=project_id,
        kind=_classify_action_kind(decision_to_make),
        description=decision_to_make,
    )

    # --- P3/P4 跳过 AI（需求 6.1）；其余调真实 Supervisor ----------------------
    level = classify_permission_level(action)
    if level in (PermissionLevel.P3, PermissionLevel.P4):
        # 占位决策：triage 字段不影响最终结果——resolve_triage 层一护栏会强制升级。
        from dual_ai_orchestrator.common.models import SupervisorDecision

        supervisor_decision = SupervisorDecision(
            decision="(强制升级，等待人工确认)",
            why=f"{level.value} 级操作由 PermissionGate 强制升级，跳过 AI 决策",
            missing_evidence="",
            required_validation="",
            allowed_actions=[],
            forbidden_shortcuts=[],
            confidence=0.0,
            escalate_to_human=True,
            triage=Triage.ESCALATE_HUMAN,
        )
    else:
        supervisor = registry.supervisor
        if supervisor is None:
            return mcp_error(
                ERR_SUPERVISOR_FAILED,
                "未配置 Supervisor 后端（DeepSeek）。请设置 DEEPSEEK_API_KEY。",
            )
        try:
            supervisor_decision = _call_supervisor(
                supervisor, decision_request, project, constitution
            )
        except RoleOutputError as exc:
            return mcp_error(ERR_SUPERVISOR_FAILED, f"Supervisor 决策解析失败：{exc}")
        except Exception as exc:  # 网络 / API 错误等
            return mcp_error(ERR_SUPERVISOR_FAILED, f"Supervisor 调用失败：{exc}")

    # --- 两层裁决（PermissionGate 确定性护栏 + Supervisor 建议）-----------------
    resolution = app.resolve_triage(supervisor_decision, action)
    triage = resolution.triage

    if triage is Triage.AUTO_DECIDE:
        # 记录决策已批准事件（需求 2.6）。
        _append_decision_event(app, project_id, action, "DECISION_APPROVED")
        return mcp_ok(
            {
                "auto_decided": True,
                "decision": supervisor_decision.decision,
                "why": supervisor_decision.why,
                "confidence": supervisor_decision.confidence,
                "allowed_actions": supervisor_decision.allowed_actions,
                "triage": triage.value,
            }
        )

    if triage is Triage.REQUEST_EVIDENCE:
        _append_decision_event(app, project_id, action, "EVIDENCE_REQUIRED")
        return mcp_ok(
            {
                "auto_decided": False,
                "missing_evidence": supervisor_decision.missing_evidence,
                "required_validation": supervisor_decision.required_validation,
                "triage": triage.value,
            }
        )

    # ESCALATE_HUMAN（含 P3/P4 FORCE_ESCALATION）
    ctx = _build_escalation_context(project_id, action, decision_to_make)
    outcome = app.escalate(ctx)
    return mcp_ok(
        {
            "escalated": True,
            "incident_id": outcome.incident_id,
            "suggested_human_action": outcome.incident_package.suggested_human_action,
            "options": list(outcome.incident_package.options),
            "irreversible_occurred": outcome.incident_package.irreversible_occurred,
            "triage": triage.value,
        }
    )


def _append_decision_event(
    app: OrchestratorApp, project_id: str, action: Action, event_type_name: str
) -> None:
    """写入一条决策事件到统一事件流（需求 2.6 可审计追溯）。"""
    from datetime import datetime, timezone

    from dual_ai_orchestrator.common.models import Event, EventType

    app.event_store.append(
        Event(
            event_id=uuid.uuid4().hex,
            project_id=project_id,
            task_id=action.action_id,
            event_type=EventType(event_type_name),
            payload_json={
                "action_kind": action.kind.value,
                "description": action.description,
            },
            created_at=datetime.now(timezone.utc),
            actor_type="control_plane",
            actor_id="mcp_decision_bridge",
            constitution_version=app.config.constitution_version,
            correlation_id=f"ide:{project_id}:{action.action_id}",
            causation_id=None,
        )
    )


def handle_list_pending_incidents(registry: AppRegistry, arguments: dict) -> list:
    """``list_pending_incidents`` 工具处理器（需求 3）。"""
    project_id = arguments.get("project_id")
    if _is_blank(project_id):
        return mcp_error(ERR_INVALID_INPUT, "project_id 必须为非空字符串")

    app = registry.get(project_id)
    incidents = _pending_incidents(app, project_id)
    return mcp_ok({"incidents": incidents})


def _pending_incidents(app: OrchestratorApp, project_id: str) -> list[dict]:
    """投影 incident_ledger，返回未被 INCIDENT_RESOLVED 关闭的 incident 列表（需求 3.2/3.3）。"""
    from dual_ai_orchestrator.common.models import EventType, IncidentPackage

    entries = app.ledger.project(LedgerType.INCIDENT, project_id=project_id)
    created: dict[str, dict] = {}
    resolved: set[str] = set()
    for entry in entries:
        incident_id = entry.payload.get("incident_id")
        if not isinstance(incident_id, str):
            continue
        if entry.event_type == EventType.INCIDENT_CREATED:
            created[incident_id] = entry.payload
        elif entry.event_type == EventType.INCIDENT_RESOLVED:
            resolved.add(incident_id)

    result: list[dict] = []
    for incident_id, payload in created.items():
        if incident_id in resolved:
            continue
        pkg_payload = payload.get("incident_package")
        if pkg_payload is None:
            continue
        pkg = IncidentPackage.model_validate(pkg_payload)
        result.append(
            {
                "incident_id": pkg.incident_id,
                "what_happened": pkg.what_happened,
                "suggested_human_action": pkg.suggested_human_action,
                "options": list(pkg.options),
                "irreversible_occurred": pkg.irreversible_occurred,
            }
        )
    return result


def handle_resolve_incident(registry: AppRegistry, arguments: dict) -> list:
    """``resolve_incident`` 工具处理器（需求 4）。"""
    project_id = arguments.get("project_id")
    incident_id = arguments.get("incident_id")
    resolution = arguments.get("resolution")
    if _is_blank(project_id):
        return mcp_error(ERR_INVALID_INPUT, "project_id 必须为非空字符串")
    if _is_blank(incident_id):
        return mcp_error(ERR_INVALID_INPUT, "incident_id 必须为非空字符串")
    if _is_blank(resolution):
        return mcp_error(ERR_INVALID_INPUT, "resolution 必须为非空字符串")

    app = registry.get(project_id)

    # 防重复解决（需求 4.4）：已解决或不存在的 incident_id 返回错误。
    pending_ids = {inc["incident_id"] for inc in _pending_incidents(app, project_id)}
    if incident_id not in pending_ids:
        return mcp_error(
            ERR_INCIDENT_NOT_FOUND,
            f"incident 不存在或已解决：{incident_id}",
        )

    try:
        event = app.resolve_incident(incident_id, resolution=resolution)
    except LookupError:
        return mcp_error(ERR_INCIDENT_NOT_FOUND, f"incident 不存在：{incident_id}")

    return mcp_ok(
        {
            "incident_id": incident_id,
            "resolved_at": event.created_at.isoformat(),
        }
    )


# ---------------------------------------------------------------------------
# MCP server construction (需求 1.4 / 7.2)
# ---------------------------------------------------------------------------
def _tool_defs() -> list:
    """返回三个工具的 :class:`mcp.types.Tool` 定义（含 JSON Schema）。"""
    from mcp.types import Tool

    request_decision = Tool(
        name="request_decision",
        description=(
            "提交决策请求，AiViber 判断是自动决策（P0/P1/P2）还是升级给用户（P3/P4）。"
            "返回三种结果之一：auto_decided、missing_evidence(REQUEST_EVIDENCE)、或 escalated。"
            "强烈建议尽量填写选填的决策上下文（evidence_per_option / reversibility / "
            "cost_and_duration / main_uncertainty 等）：审查者（DeepSeek）据此做判断，"
            "上下文越完整、自动决策质量越高；留空会被诚实标注为'未提供'。"
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "项目标识符，用于隔离多项目数据"},
                "context": {"type": "string", "description": "描述 IDE Agent 当前正在做什么的上下文（映射为 current_objective）"},
                "decision_to_make": {"type": "string", "description": "需要决策的具体问题描述"},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "description": "可选方案列表，至少包含两个选项",
                },
                "completed": {
                    "type": "string",
                    "description": "（选填）到目前为止已经完成的工作摘要，帮助审查者理解所处阶段",
                },
                "evidence_per_option": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "（强烈建议）与 options 等长的数组，逐项说明支持该选项的证据/依据；缺项标注为未提供",
                },
                "cost_and_duration": {
                    "type": "string",
                    "description": "（选填）该决策涉及的代价与预计工期",
                },
                "reversibility": {
                    "type": "string",
                    "description": "（强烈建议）该决策是否可逆、回退成本如何——直接影响风险定级",
                },
                "main_uncertainty": {
                    "type": "string",
                    "description": "（选填）当前最大的不确定性是什么",
                },
                "recommended_choice": {
                    "type": "string",
                    "description": "（选填）IDE Agent 自己倾向的选项及理由",
                },
                "if_postponed": {
                    "type": "string",
                    "description": "（选填）若该决策推迟会发生什么",
                },
            },
            "required": ["project_id", "context", "decision_to_make", "options"],
        },
    )
    list_pending = Tool(
        name="list_pending_incidents",
        description="查询当前项目中所有待处理的升级事件（Incidents），含人工确认所需信息。",
        inputSchema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "项目标识符"},
            },
            "required": ["project_id"],
        },
    )
    resolve = Tool(
        name="resolve_incident",
        description="提交人工决策，将待处理的升级事件标记为已解决。",
        inputSchema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "项目标识符"},
                "incident_id": {"type": "string", "description": "待解决的升级事件 ID"},
                "resolution": {"type": "string", "description": "人工决策内容描述"},
            },
            "required": ["project_id", "incident_id", "resolution"],
        },
    )
    return [request_decision, list_pending, resolve]


def build_mcp_server(registry: AppRegistry):
    """构建并注册三个工具的 MCP :class:`Server`（需求 1.4 / 7.2 / 8.1）。"""
    from mcp.server import Server

    server = Server(SERVER_NAME)

    @server.list_tools()
    async def list_tools():  # noqa: D401 — mcp decorator handler
        return _tool_defs()

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):  # noqa: D401
        if name == "request_decision":
            return handle_request_decision(registry, arguments)
        if name == "list_pending_incidents":
            return handle_list_pending_incidents(registry, arguments)
        if name == "resolve_incident":
            return handle_resolve_incident(registry, arguments)
        raise ValueError(f"Unknown tool: {name}")

    return server


def _load_supervisor() -> SupervisorRole | None:
    """加载真实 DeepSeek Supervisor；缺少密钥时返回 None（工具调用时再报错）。"""
    try:
        from dual_ai_orchestrator.providers.deepseek import load_deepseek_adapter

        adapter = load_deepseek_adapter()
        return SupervisorRole(adapter)
    except Exception as exc:  # 缺 DEEPSEEK_API_KEY 等
        print(
            f"[aiviber-mcp] 警告：未能加载 DeepSeek Supervisor（{exc}）。"
            "request_decision 的 P0/P1/P2 自动决策将不可用，P3/P4 升级仍可用。",
            file=sys.stderr,
        )
        return None


async def _run() -> None:
    """初始化数据库、构建服务器并进入 stdio 服务循环。"""
    from mcp.server.stdio import stdio_server

    db_path = Path(_env_db_path())
    try:
        conn = init_db(db_path)
    except Exception as exc:  # 启动期致命错误（需求 1.6）
        print(f"[aiviber-mcp] 数据库初始化失败：{exc}", file=sys.stderr)
        sys.exit(1)

    registry = AppRegistry(conn, supervisor=_load_supervisor())
    server = build_mcp_server(registry)

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


def _env_db_path() -> str:
    import os

    return os.environ.get("AIVIBER_MCP_DB", str(DB_PATH))


def main() -> None:
    """同步入口（``python -m dual_ai_orchestrator.app.mcp_server``）。"""
    asyncio.run(_run())


if __name__ == "__main__":
    main()
