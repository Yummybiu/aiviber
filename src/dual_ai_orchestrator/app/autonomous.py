"""Autonomous Workbench — the project's full Control Plane + Cognitive Plane
wired to a real tool-using Executor (GPT function-calling) and a Supervisor
(DeepSeek).  Every action is gated, budgeted, logged, and — when the risk is
too high — escalated to the human.

This is the "governed autonomous work" realisation of the dual-plane
architecture: the AI resolves uncertainty; the Control Plane maintains
certainty.  The human watches from the web dashboard and steps in only at
escalation points (P3 / P4 / budget hard-stop).
"""

from __future__ import annotations

import json
import os
import queue
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from dual_ai_orchestrator.app.vibe import build_default_vibe_adapters
from dual_ai_orchestrator.cognitive_plane.tools import (
    OPENAI_TOOLS,
    Tool,
    get_tool,
    sandbox_root,
)
from dual_ai_orchestrator.common.models import (
    Budget,
    Event,
    EventType,
)
from dual_ai_orchestrator.control_plane.cost_sentinel import CostSentinel
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationCategory,
    EscalationContext,
    EscalationGateway,
    IncidentOptionSet,
)
from dual_ai_orchestrator.control_plane.permission_gate import (
    Action,
    ActionKind,
    PermissionGate,
)
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import (
    ClaimRisk,
    ClaimUnderReview,
    EvidenceFirewall,
    EvidenceFirewallError,
)
from dual_ai_orchestrator.cognitive_plane.action_classifier import classify_action_kind
from dual_ai_orchestrator.cognitive_plane.research_plan import (
    DEFAULT_STAGE_TEMPLATE,
    ResearchPlan,
    derive_plan_state,
    plan_from_proposal,
)
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.cognitive_plane.triage import TriageContext, resolve_triage
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    VerificationOrchestrator,
)
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import (
    CheckpointRef,
    ClaimLevel,
    ClaimPolicy,
    ControlPlaneVerdict,
    DecisionRequest,
    Option,
    Project,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    SideEffectClass,
    SideEffectLevel,
    SupervisorDecision,
    Task,
    TaskState,
    Triage,
)
from dual_ai_orchestrator.control_plane.permission_gate import (
    PermissionLevel,
    classify_permission_level,
)
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore

__all__ = [
    "AutonomousSession",
    "TOOL_TO_ACTION_KIND",
    "default_workspace_base",
    "project_db_path",
    "project_id_for",
]


def default_workspace_base() -> str:
    """The root under which autonomous project workspaces are created.

    Deliberately OUTSIDE the AiViber source tree so the tool-using Executor can
    never reach the platform's own code. Override with the ``AIVIBER_WORKSPACE``
    environment variable.
    """
    env = os.environ.get("AIVIBER_WORKSPACE")
    if env and env.strip():
        return os.path.normpath(os.path.abspath(env.strip()))
    # repo root is .../Ai-agent-论坛; place the workspace as a sibling.
    repo_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    return os.path.join(os.path.dirname(repo_root), "AiViber-Workspace")


def _resolve_workspace_dir(workspace_dir: str | None) -> str:
    """Resolve the per-session workspace directory.

    * An absolute path is used as-is.
    * A bare name (e.g. ``"my_paper"``) is created under
      :func:`default_workspace_base`.
    * ``None`` falls back to a ``project`` folder under the base.
    """
    base = default_workspace_base()
    name = (workspace_dir or "").strip()
    if not name:
        return os.path.join(base, "project")
    if os.path.isabs(name):
        return os.path.normpath(os.path.abspath(name))
    return os.path.normpath(os.path.join(base, name))


def project_db_path(workspace_dir: str) -> str:
    """The durable per-project SQLite path: ``<workspace>/.aiviber/project.db``.

    Co-locating the database with the project workspace makes the project a
    self-contained, resumable unit: reopen the same workspace and its full
    append-only event stream (history / decisions / escalations) is still there.
    """
    meta = os.path.join(workspace_dir, ".aiviber")
    os.makedirs(meta, exist_ok=True)
    return os.path.join(meta, "project.db")


def project_id_for(workspace_dir: str) -> str:
    """Derive a stable project id from the workspace folder name.

    Distinct projects (workspaces) keep distinct event streams; reopening the
    same workspace reuses the same id so history accumulates rather than mixing.
    """
    leaf = os.path.basename(os.path.normpath(workspace_dir)).strip()
    return leaf or "autonomous"

# ═══════════════════════════════════════════════════════════════════════════
# Tool → ActionKind mapping (for Permission Gate)
# ═══════════════════════════════════════════════════════════════════════════

#: Permission level → escalation category (for an escalated fork decision).
_LEVEL_TO_ESCALATION = {
    PermissionLevel.P4: EscalationCategory.PERMISSION_P4_IRREVERSIBLE,
    PermissionLevel.P3: EscalationCategory.PERMISSION_P3_DIRECTION,
}

TOOL_TO_ACTION_KIND: dict[str, ActionKind] = {
    "read_file": ActionKind.READ_ARTIFACT,
    "list_directory": ActionKind.QUERY_STATE,
    "search_code": ActionKind.READ_ARTIFACT,
    "write_file": ActionKind.EDIT_LOCAL_FILE,
    "run_command": ActionKind.RUN_EXPERIMENT,
    "git_diff": ActionKind.READ_ARTIFACT,
    "git_log": ActionKind.READ_ARTIFACT,
    "assert_claim": ActionKind.QUERY_STATE,
    "search_literature": ActionKind.READ_ARTIFACT,
    "request_decision": ActionKind.QUERY_STATE,
    "propose_plan": ActionKind.QUERY_STATE,
    "complete_stage": ActionKind.QUERY_STATE,
}

_EXECUTOR_SYSTEM = """\
你是【执行者 Agent】,一个能操作电脑完成任务的 AI。你有以下工具:

- read_file(path) — 读取文件
- write_file(path, content) — 写入文件
- list_directory(path) — 列出目录
- search_code(pattern, path) — 搜索代码
- run_command(command) — 执行命令(验证改动、运行测试等)
- search_literature(query) — 在 arXiv 检索真实论文。做文献综述/找相关工作/为论断找引用时先用它,
  引用查到的真实论文(不要凭记忆编造引用)。
- assert_claim(statement, ...) — 当你得出一个【承重结论】(会写进论文/报告、影响方向
  判断的关键论断,如"方法X优于基线/达到SOTA/某机制成立")时调用,登记结论与支撑证据,
  交独立审查者复核后才采纳。普通步骤不要调用。
- request_decision(decision_to_make, options, ...) — 当你走到【方向性/方法设计岔路口】
  (如"用对比学习还是蒸馏""消融怎么设计""是否换数据集""现在成文还是补实验")需要在多方案中
  抉择时调用。审查者跨族评议 + 确定性裁决会把结论返回给你:可逆的方法论选择会自动定夺让你照做,
  高风险/不可逆(发表/投稿/删数据/换主线/上调结论强度)则升级给人。务必【如实】填写 reversibility
  (可逆性)——它决定能否自动定夺;不可逆的决策谎称可逆不会生效(高风险关键词永远强制升级)。
  把方案、各方案证据、可逆性、不确定性、你的推荐都填上。
- propose_plan(stages) — 【项目刚开始且还没有计划时】调用一次,提出从 0 到 100 的研究阶段计划。
- complete_stage(stage_id, summary) — 当你判断当前研究阶段已完成、可进入下一阶段时调用,经复核把关后进阶。

工作原则: 你按【研究阶段计划】逐阶段推进——每轮开头会告诉你当前在哪个阶段、目标是什么。
没有计划时先 propose_plan;聚焦推进当前阶段,达成目标后用 complete_stage 进入下一阶段,不要跳阶段。
先了解现状(读文件/列目录/搜索),再动手(写代码),然后验证(跑命令)。
得出承重结论时用 assert_claim 登记并附上证据;遇到方法/方向岔路口时用 request_decision 求裁决,
并按返回的裁决结论继续。

【实验结果约定】用户负责跑实验,会把实验输出(metrics.json / results.csv / 日志等)放在工作区的
`inputs/` 目录。当你需要实验数据来支撑结论时,先 list_directory("inputs") 看有哪些结果文件,
再 read_file 读取真实数字。做 assert_claim 时,raw_evidence_references 必须引用 `inputs/` 下
【真实存在】的文件路径——审查者会核实这些文件是否真的存在,引用不存在的文件等于没有证据,会被判证据不足。
不要编造实验数字或结果文件路径。用中文输出,每条回复聚焦在完成任务上,简洁高效。"""

_SUPERVISOR_SYSTEM = """\
你是【审查者】,一位严格务实的代码/内容审查者。审查执行者的工作成果。

重要约束: 你【没有任何工具】,不能读文件、不能执行命令。请【仅】根据下面提供的
"执行者工作总结"做判断,绝不要尝试调用 read_file / run_command 等工具,也不要输出
任何 <tool>、<read_file> 之类的标签——那样无效。如果信息不足以确认,就基于现有总结
给出你的最佳判断。

审查清单: 1)是否正确完成任务 2)质量是否合格 3)是否有明显遗漏 4)是否引入风险

输出格式(用中文,必须以下列三种之一开头):
- 工作合格且无风险 → "APPROVED: <一句话总结>"
- 需要修改 → "REVISION_NEEDED: <具体问题>"
- 涉及不可逆操作/安全风险/方向性变更 → "ESCALATE: <原因>"\
"""

# ═══════════════════════════════════════════════════════════════════════════
# AutonomousSession
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class _SessionState:
    tasks_completed: int = 0
    tools_called: int = 0
    rounds_total: int = 0
    budget_consumed: float = 0.0
    escalations: list = field(default_factory=list)
    events: list = field(default_factory=list)
    #: Real model-call usage accounting (not via CostSentinel, which this
    #: relay-direct loop never reserves against). Calls counted per role; tokens
    #: summed from each Completion's ``raw["usage"]`` when the relay returns it.
    model_calls: dict = field(default_factory=lambda: {"executor": 0, "supervisor": 0, "verifier": 0})
    total_tokens: int = 0
    tokens_known: bool = False


class AutonomousSession:
    """Governed autonomous work loop: Executor(GPT+Tools) ↔ Supervisor(DeepSeek).

    Every tool call passes through :class:`PermissionGate`.  Every model call
    goes through :class:`CostSentinel`.  Every significant event is written to
    the :class:`EventStore`.  High-risk decisions are escalated to the human
    via the :class:`EscalationGateway`.
    """

    def __init__(
        self,
        task: str,
        *,
        db_path: str = ":memory:",
        max_rounds: int = 3,
        budget_limit: float = 5.0,  # dollars
        timeout: float = 180.0,
        workspace_dir: str | None = None,
        executor_model: str | None = None,
        supervisor_model: str | None = None,
        human_directive: str | None = None,
        central_question: str | None = None,
        primary_claim: str | None = None,
        field: str | None = None,
        publication_target: str | None = None,
    ) -> None:
        self.task = task
        self.max_rounds = max_rounds
        self.timeout = timeout
        # Constitution-defining inputs (R2.1/R29.4 protected fields). When the
        # user supplies them they become the project's load-bearing anchors —
        # the central_question / primary_claim the Verifier checks claims against
        # and the AI cannot drift from. Empty → honest placeholder (legacy).
        self.central_question = (central_question or "").strip()
        self.primary_claim = (primary_claim or "").strip()
        self.field = (field or "").strip()
        self.publication_target = (publication_target or "").strip()
        self.budget_limit = budget_limit
        # A trusted human directive carried into this run's first Executor turn
        # (R21.4): the operator approved/redirected a paused escalation and asked
        # the project to continue with this guidance.
        self.human_directive = (human_directive or "").strip()
        self._req_supervisor_model = (supervisor_model or "").strip() or None
        # The Executor here drives a *tool-calling* loop; not every relay model
        # supports function-calling reliably (gpt-5.5/gpt-4o time out on the
        # freemodel relay, gpt-4o-mini works). Default to a known tool-capable
        # model, overridable via arg or AIVIBER_EXECUTOR_MODEL.
        self.executor_model = (
            executor_model
            or os.environ.get("AIVIBER_EXECUTOR_MODEL")
            or "gpt-4o-mini"
        )
        self._req_executor_model = (executor_model or "").strip() or None

        # -- workspace sandbox: confine all tool file/command access here so the
        #    real tool-using Executor can write files autonomously WITHOUT being
        #    able to touch anything outside this directory (safety boundary).
        self.workspace_dir = _resolve_workspace_dir(workspace_dir)
        os.makedirs(self.workspace_dir, exist_ok=True)
        # Convention: the user drops real experiment outputs (metrics.json /
        # results.csv / logs) into <workspace>/inputs; the Executor reads them and
        # cites them as evidence (existence is verified before review).
        self.inputs_dir = os.path.join(self.workspace_dir, "inputs")
        os.makedirs(self.inputs_dir, exist_ok=True)

        # -- project identity + durable storage. ``db_path="auto"`` co-locates a
        #    persistent SQLite db with the workspace so the project survives
        #    restarts and can be resumed (its event stream is the project's
        #    memory). Tests pass ``":memory:"`` for an ephemeral run.
        self.project_id = project_id_for(self.workspace_dir)
        if db_path == "auto":
            self._db_path = project_db_path(self.workspace_dir)
            self.persistent = True
        else:
            self._db_path = db_path
            self.persistent = db_path not in (":memory:", "")

        # -- persistence + control plane are wired lazily in the worker thread
        #    (_run): the SQLite connection must be created and used on the same
        #    thread that drives the loop, so we defer it out of __init__.
        self._conn = None
        self._event_store = None
        self._permission_gate = None
        self._cost_sentinel = None

        # -- wiring: cognitive plane adapters --
        # Prefer the Kiro relay (reliable tool-calling, cross-family models) when
        # configured; fall back to the freemodel relay + DeepSeek otherwise.
        from dual_ai_orchestrator.providers.kiro_api import (
            kiro_api_available,
            load_kiro_api_config,
            make_kiro_api_adapter,
        )

        if kiro_api_available():
            kcfg = load_kiro_api_config()
            ex_model = self._req_executor_model or os.environ.get("AIVIBER_EXECUTOR_MODEL") or kcfg.executor_model
            sup_model = self._req_supervisor_model or kcfg.supervisor_model
            self.executor_model = ex_model
            self.supervisor_model = sup_model
            self.backend = "kiro"
            self._executor_adapter = make_kiro_api_adapter(
                kcfg, name="executor", model=ex_model, timeout=timeout
            )
            self._supervisor_adapter = make_kiro_api_adapter(
                kcfg, name="supervisor", model=sup_model, timeout=timeout
            )
            self._supervisor_ref = ProviderRef(provider="kiro", model=sup_model)
            self._executor_ref = ProviderRef(provider="kiro", model=ex_model)
        else:
            from dual_ai_orchestrator.providers.freemodel import (
                load_freemodel_config,
                make_adapter,
            )
            from dual_ai_orchestrator.providers.deepseek import load_deepseek_adapter

            self.backend = "freemodel"
            _cfg = load_freemodel_config()
            self._executor_adapter = make_adapter(
                _cfg, name="executor", model=self.executor_model, timeout=timeout
            )
            self._supervisor_adapter = load_deepseek_adapter(name="supervisor", timeout=timeout)
            self.supervisor_model = "deepseek"
            self._supervisor_ref = ProviderRef(provider="deepseek", model="deepseek-v4")
            self._executor_ref = ProviderRef(provider="freemodel", model=self.executor_model)

        # -- independent Verifier (B'): cross-model-family review of load-bearing
        #    claims (防共同幻觉/claim 漂移). The Verifier runs memoryless on the
        #    Supervisor backend (R1.9) which is already cross-family with the
        #    Executor; for a HIGH-risk claim the Evidence Firewall additionally
        #    requires a candidate cross-family with the Supervisor.
        self._verifier_role = VerifierRole(self._supervisor_adapter)
        self._evidence_firewall = EvidenceFirewall(
            self._supervisor_ref,
            verifier_candidates=(self._executor_ref,),
        )
        # Structured decision reviewer: at a method/design fork the Executor's
        # request_decision is packaged into a DecisionRequest and run past this
        # role (cross-family with the Executor) for a structured SupervisorDecision,
        # then the deterministic two-layer triage decides AUTO/EVIDENCE/ESCALATE.
        self._supervisor_role = SupervisorRole(self._supervisor_adapter)
        self._state = _SessionState()
        self._last_review = ""

        # -- SSE queue --
        self._queue: queue.Queue[dict | None] = queue.Queue()
        self._stop_event = threading.Event()

    def _wire_db(self) -> None:
        """Create the SQLite connection + control plane on the calling thread."""
        self._conn = init_db(self._db_path)
        self._event_store = EventStore(self._conn)
        # CostSentinel must exist before the PermissionGate: gating a P2
        # (cost-bearing) action requires the gate to hold a CostSentinel, else it
        # refuses to rule. (Build order bug: the gate was created without it.)
        self._cost_sentinel = CostSentinel(
            self._conn, self._event_store,
            project_id=self.project_id,
            hard_budget=self.budget_limit,
        )
        self._permission_gate = PermissionGate(
            self._event_store, cost_sentinel=self._cost_sentinel,
        )
        # Independent-review pipeline (B'): the Escalation Gateway raises a
        # deduplicated Incident when a claim is contradicted / high-risk so it
        # surfaces in the same human-resolution channel as P3/P4 escalations.
        self._escalation_gateway = EscalationGateway(self._event_store)
        self._verification = VerificationOrchestrator(
            evidence_firewall=self._evidence_firewall,
            verifier_role=self._verifier_role,
            event_store=self._event_store,
            project_id=self.project_id,
            escalation_gateway=self._escalation_gateway,
        )

    def _default_constitution(self) -> ProjectConstitution:
        """The project constitution — anchored to the user's inputs when given.

        ``central_question`` / ``primary_claim`` are the R29.4 protected anchors:
        the Verifier checks load-bearing claims against the primary_claim and the
        AI cannot drift from them. When the user supplied them (web constitution
        form) they are used verbatim; otherwise an honest placeholder keeps the
        firewall projection well-formed (legacy behaviour).
        """
        return ProjectConstitution(
            version=1,
            identity="使用 AiViber 自治工作台推进研究的研究者",
            central_question=getattr(self, "central_question", "") or "（未指定核心问题）",
            primary_claim=getattr(self, "primary_claim", "") or "（未指定核心主张）",
            publication_target=getattr(self, "publication_target", "") or "未指定",
            ethics_policy="不伪造数据、不夸大结论",
            claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.INTERPRETATION),
            priority=["证据充分性", "可复现性"],
            resource_constraints=ResourceConstraint(allow_gpu=False),
        )

    def _project(self) -> Project:
        """A minimal Project so the Supervisor can deliberate over a decision.

        The web Auto tab does not collect a full Project spec; the Supervisor
        reads goal/field for context. Providers are stamped from the resolved
        backend so cross-family review remains meaningful.
        """
        return Project(
            project_id=self.project_id,
            goal=self.task[:2000] or "推进自治项目",
            field=getattr(self, "field", "") or "（未指定领域）",
            artifact_type="paper_draft",
            executor_provider=self._executor_ref,
            supervisor_provider=self._supervisor_ref,
        )

    # ── decision fork (request_decision) ──────────────────────────────────────
    def _intercept_tool_call(self, name: str, args: dict) -> str | None:
        """Tool interceptor for the Executor loop.

        Handles the governance tools itself (decision fork / plan / stage
        completion); every other tool returns ``None`` so the default registry
        runs it.
        """
        if name == "request_decision":
            return self._handle_decision(dict(args or {}))
        if name == "propose_plan":
            return self._handle_propose_plan(dict(args or {}))
        if name == "complete_stage":
            return self._handle_complete_stage(dict(args or {}))
        return None

    # ── research plan / stages (论文阶段规划器) ───────────────────────────────
    def _all_events(self) -> list:
        """All events for this project (empty on failure / no store)."""
        if self._event_store is None:
            return []
        try:
            return self._event_store.query(project_id=self.project_id)
        except Exception:
            return []

    def _refresh_plan_state(self) -> None:
        from dual_ai_orchestrator.cognitive_plane.research_plan import derive_plan_state as _d
        self._plan_state = _d(self._all_events())

    def _emit_plan_state(self) -> None:
        st = getattr(self, "_plan_state", None)
        if st is None or not st.has_plan:
            self._emit({"type": "plan_state", "has_plan": False,
                         "message": "尚无研究计划——执行者将先提出阶段计划。"})
            return
        done, total = st.progress()
        cur = st.current_stage
        self._emit({
            "type": "plan_state", "has_plan": True,
            "stages": [{"id": s.stage_id, "title": s.title,
                         "done": s.stage_id in st.completed_stage_ids,
                         "current": (cur is not None and s.stage_id == cur.stage_id),
                         "needs_human": s.needs_human}
                        for s in st.plan.stages],
            "progress": [done, total], "finished": st.finished,
            "current_stage": (cur.title if cur else None),
            "message": (f"研究计划进度 {done}/{total}"
                         + (f"，当前阶段：{cur.title}" if cur else "，全部阶段已完成")),
        })

    def _stage_prompt_prefix(self) -> str:
        """A per-turn preamble scoping the Executor to the current research stage."""
        st = getattr(self, "_plan_state", None)
        if st is None or not st.has_plan:
            return (
                "【研究计划】本项目还没有阶段计划。请先调用 propose_plan 提出一份从 0 到 100 的"
                "研究阶段计划（需要用户亲自跑实验的阶段把 needs_human 设为 true），然后再开始推进。\n\n"
            )
        cur = st.current_stage
        if cur is None:
            return "【研究计划】所有阶段已完成。请做最后的整体检查与收尾。\n\n"
        done, total = st.progress()
        if cur.needs_human:
            return (
                f"【当前阶段 {done + 1}/{total}：{cur.title}（需要用户亲自完成）】\n"
                f"阶段目标：{cur.goal}\n"
                f"这是【交给用户】的阶段：请你产出一份**详细、可执行的实验方案**（要跑哪些实验、"
                f"用什么数据/基线/指标、预期输出哪些结果文件），写清楚后调用 complete_stage 提交。"
                f"系统会在此【挂起】等用户运行实验并把结果放进 inputs/，之后再继续。"
                f"不要自己编造实验结果。\n\n"
            )
        return (
            f"【当前阶段 {done + 1}/{total}：{cur.title}】\n"
            f"阶段目标：{cur.goal}\n"
            f"请聚焦推进【本阶段】并在本轮内**务必收尾**：先用工具完成必要工作（如需检索文献，"
            f"查几篇够用即可，不要反复检索），把成果**写入文件**，然后**调用 complete_stage("
            f"stage_id='{cur.stage_id}')** 并附成果总结提交复核——不要只检索/只思考却不产出文件、"
            f"也不要不调用 complete_stage 就停。系统会经复核把关后进入下一阶段。不要跳阶段。\n\n"
        )

    def _handle_propose_plan(self, args: dict) -> str:
        """Record the AI's proposed research plan to the event stream (开场生成)."""
        st = getattr(self, "_plan_state", None)
        if st is not None and st.has_plan:
            return "[计划已存在] 项目已有研究计划，无需重复提出。请按当前阶段继续推进。"
        plan = plan_from_proposal(args.get("stages"))
        self._record_event(EventType.PLAN_CREATED, {"stages": plan.to_list()})
        self._refresh_plan_state()
        self._emit({"type": "plan_created",
                     "stages": [{"id": s.stage_id, "title": s.title,
                                  "needs_human": s.needs_human} for s in plan.stages],
                     "message": f"研究计划已确定，共 {len(plan.stages)} 个阶段。"})
        self._emit_plan_state()
        first = plan.stages[0] if plan.stages else None
        nxt = f"第一个阶段是「{first.title}」：{first.goal}" if first else ""
        return (
            f"[研究计划已登记] 共 {len(plan.stages)} 个阶段。{nxt}\n"
            f"请从第一个阶段开始推进，完成后用 complete_stage 进入下一阶段。"
        )

    def _handle_complete_stage(self, args: dict) -> str:
        """Advance past the current stage — gated by independent review (复核把关)."""
        st = getattr(self, "_plan_state", None)
        if st is None or not st.has_plan or st.current_stage is None:
            return "[无可完成的阶段] 当前没有进行中的研究计划阶段。"
        cur = st.current_stage
        stage_id = str(args.get("stage_id") or cur.stage_id)
        summary = str(args.get("summary") or "")

        # Stages advance in order; only the current stage can be completed.
        if stage_id != cur.stage_id:
            return (f"[阶段不匹配] 当前阶段是「{cur.title}」({cur.stage_id})，"
                    f"请先完成它再进入下一阶段，不能跳到 {stage_id}。")

        # The experiment stage is the human handoff: the AI has delivered a plan;
        # mark it done and pause for the user to run it and drop results in inputs/.
        if cur.needs_human:
            self._record_event(EventType.STAGE_COMPLETED,
                                {"stage_id": cur.stage_id, "summary": summary[:500],
                                 "handoff": "human"})
            self._refresh_plan_state()
            self._emit({"type": "stage_completed", "stage_id": cur.stage_id,
                         "title": cur.title, "handoff": "human",
                         "message": f"实验方案已交付。阶段「{cur.title}」挂起，等你运行实验。"})
            self._emit_plan_state()
            self._emit_escalation(
                f"实验阶段「{cur.title}」需要你亲自运行实验",
                level="P2", irreversible=False,
                message="⏸ 实验方案已就绪 → 请运行实验并把结果放入 inputs/，然后重新开始本项目以继续。",
            )
            self._stop_event.set()
            return (
                f"[阶段已交付，挂起等待用户] 实验方案已提交。系统在此暂停，"
                f"请用户运行实验并把结果文件放入 inputs/ 目录，然后重新开始本项目，"
                f"AI 将读取真实结果进入下一阶段「结果分析」。现在请停止，不要编造实验结果。"
            )

        # Non-human stage: gate completion through the cross-family Supervisor
        # (复核把关) — only an APPROVED review actually advances the stage.
        verdict = self._review_stage_completion(cur.title, cur.goal, summary)
        if verdict.startswith("APPROVED"):
            self._record_event(EventType.STAGE_COMPLETED,
                                {"stage_id": cur.stage_id, "summary": summary[:500]})
            self._refresh_plan_state()
            new_st = self._plan_state
            self._emit({"type": "stage_completed", "stage_id": cur.stage_id,
                         "title": cur.title,
                         "message": f"阶段「{cur.title}」复核通过 ✓ 进入下一阶段。"})
            self._emit_plan_state()
            if new_st.finished or new_st.current_stage is None:
                return (f"[阶段完成 ✓] 「{cur.title}」已通过复核，且这是最后一个阶段——"
                        f"研究计划全部完成。请做收尾总结。")
            nxt = new_st.current_stage
            return (f"[阶段完成 ✓] 「{cur.title}」已通过复核。进入下一阶段「{nxt.title}」：{nxt.goal}。"
                    f"请开始推进新阶段。")
        # Not approved → stay on this stage and revise.
        self._emit({"type": "stage_blocked", "stage_id": cur.stage_id, "title": cur.title,
                     "message": f"阶段「{cur.title}」复核未通过，需继续完善。",
                     "review": verdict[:300]})
        return (f"[阶段未通过复核] 「{cur.title}」还不能算完成。复核意见：{verdict}\n"
                f"请根据意见继续完善本阶段，再调用 complete_stage。")

    def _review_stage_completion(self, title: str, goal: str, summary: str) -> str:
        """Independent review of a stage-completion claim (复核把关).

        Reuses the Supervisor backend in a focused review; returns a string that
        starts with ``APPROVED`` when the stage may advance, else a reason. On a
        reviewer error it fails *closed* (stage does not advance) so a stage is
        never silently skipped.
        """
        from dual_ai_orchestrator.providers.interface import Prompt

        system = (
            "你是研究阶段的把关审查者。判断【某研究阶段是否真的完成、可以进入下一阶段】。"
            "只看下面提供的阶段目标与执行者的完成总结。若成果确实达成阶段目标、无明显遗漏，"
            "回复以 'APPROVED:' 开头加一句理由；否则回复以 'REVISION:' 开头并指出缺什么。"
            "不要调用任何工具。"
        )
        user = f"阶段：{title}\n阶段目标：{goal}\n\n执行者的完成总结：\n{summary[:2000]}"
        try:
            comp = self._supervisor_adapter.invoke("supervisor", Prompt(system=system, user=user))
            self._record_usage("supervisor", comp)
            text = (comp.text or "").strip()
            return text or "REVISION: 复核未返回有效意见，按未通过处理。"
        except Exception as exc:
            return f"REVISION: 复核调用失败（{exc}），为稳妥不予进阶。"

    def _handle_decision(self, args: dict) -> str:
        """Package a fork into a DecisionRequest, review it, and return the verdict.

        Wired as the ``request_decision`` tool interceptor: the Executor calls the
        tool at a method/design fork; this packages a canonical DecisionRequest,
        runs it past the cross-family Supervisor (structured SupervisorDecision)
        and the deterministic two-layer triage (the PermissionGate level overrides
        the AI's suggestion — P3/P4 force-escalate, AI cannot bypass). The verdict
        text is fed back to the Executor as the tool result so it continues with a
        governed decision; an ESCALATE_HUMAN stops the loop and raises an Incident.
        """
        dr = self._build_decision_request(args)
        self._emit({"type": "decision_request",
                     "decision": dr.decision_to_make[:300],
                     "options": [{"id": o.option_id, "desc": o.description[:200]} for o in dr.options],
                     "recommended": dr.recommended_choice[:200],
                     "reversibility": dr.reversibility[:200]})

        constitution = self._default_constitution()
        project = self._project()
        try:
            sd = self._supervisor_role.decide(dr, project, constitution)
            self._record_usage("supervisor")  # one decision-review model call
        except Exception as exc:
            # A reviewer failure must not silently auto-proceed on a fork →
            # fail-safe escalate so a human looks (R8 spirit).
            self._emit({"type": "decision_verdict", "triage": "ESCALATE_HUMAN",
                         "decision": dr.decision_to_make[:200],
                         "reason": f"审查者评议失败，fail-safe 升级：{exc}"})
            self._raise_decision_incident(dr, PermissionLevel.P3)
            self._stop_event.set()
            return ("[决策已升级人工] 审查者评议失败，按安全优先升级给人。请停止当前工作并等待人工指示。")

        # Two-layer triage: deterministic permission level overrides AI suggestion.
        from dual_ai_orchestrator.control_plane.permission_gate import Action

        action = Action(
            action_id=str(uuid.uuid4()),
            project_id=self.project_id,
            kind=classify_action_kind(dr.decision_to_make),
            description=dr.decision_to_make,
        )
        level = self._decision_level(dr, action)
        gate_verdict = (
            ControlPlaneVerdict.FORCE_ESCALATION
            if level in (PermissionLevel.P3, PermissionLevel.P4)
            else ControlPlaneVerdict.ALLOW_EXECUTION
        )
        final_triage = resolve_triage(sd, gate_verdict=gate_verdict, context=TriageContext())

        self._record_event(EventType.PERMISSION_DECIDED, {
            "decision": dr.decision_to_make[:200], "level": level.value,
            "triage": final_triage.value, "supervisor_decision": sd.decision[:200],
        })

        if final_triage is Triage.ESCALATE_HUMAN:
            self._emit({"type": "decision_verdict", "triage": "ESCALATE_HUMAN",
                         "decision": dr.decision_to_make[:200], "level": level.value,
                         "supervisor": sd.decision[:300],
                         "reason": f"权限级别 {level.value} → 必须由人确认"})
            incident_id = self._raise_decision_incident(dr, level)
            self._emit_escalation(
                f"方向性决策需人工确认（{level.value}）：{dr.decision_to_make[:120]}",
                level=level.value, irreversible=level is PermissionLevel.P4,
                message=f"⚠️ 决策升级（{level.value}）→ 等你拍板",
                incident_id=incident_id,
            )
            self._stop_event.set()
            return (
                f"[决策已升级人工] 该决策属 {level.value} 级（方向性/不可逆），按制度必须由人确认，"
                f"AI 不能自行决定。请【停止】当前工作并等待人工指示，不要继续执行该决策。"
                f"\n审查者意见（仅供参考）：{sd.decision}"
            )

        if final_triage is Triage.REQUEST_EVIDENCE:
            self._emit({"type": "decision_verdict", "triage": "REQUEST_EVIDENCE",
                         "decision": dr.decision_to_make[:200], "level": level.value,
                         "supervisor": sd.decision[:300],
                         "missing": sd.missing_evidence[:300]})
            return (
                f"[需补充证据后再定] 审查者认为当前证据不足以拍板该决策。"
                f"\n缺失证据：{sd.missing_evidence or '（未具体说明，请补充支撑材料）'}"
                f"\n请先补齐上述证据/验证，再就该决策继续。审查者建议：{sd.decision}"
            )

        # AUTO_DECIDE: low-risk → the governed decision is returned to continue.
        self._emit({"type": "decision_verdict", "triage": "AUTO_DECIDE",
                     "decision": dr.decision_to_make[:200], "level": level.value,
                     "supervisor": sd.decision[:300]})
        allowed = "、".join(sd.allowed_actions[:6]) if sd.allowed_actions else "（无特别限定）"
        forbidden = "、".join(sd.forbidden_shortcuts[:6]) if sd.forbidden_shortcuts else "（无）"
        return (
            f"[决策已裁定 · 自动通过（{level.value}）] 结论：{sd.decision}"
            f"\n理由：{sd.why}"
            f"\n允许的动作：{allowed}\n禁止的捷径：{forbidden}"
            f"\n请据此结论继续推进。"
        )

    _REVERSIBLE_HINTS = ("可逆", "能回退", "可回退", "能撤销", "可撤销", "可恢复",
                         "能恢复", "reversible", "can revert", "can undo", "low risk", "低风险")
    _IRREVERSIBLE_HINTS = ("不可逆", "无法回退", "不能回退", "无法撤销", "不能撤销",
                           "无法恢复", "irreversible", "cannot revert", "cannot undo", "永久")

    def _is_reversible(self, reversibility: str) -> bool:
        """Did the Executor credibly declare this decision reversible?

        Used only to let a genuinely reversible, otherwise-unclassifiable
        method/design fork be auto-decided rather than fail-safe escalated
        (user-chosen policy: 方法论决策默认自决). An explicit irreversible signal
        always wins, so the Executor cannot downgrade a one-way door by omission.
        """
        text = (reversibility or "").lower()
        if any(h in text for h in self._IRREVERSIBLE_HINTS):
            return False
        return any(h in text for h in self._REVERSIBLE_HINTS)

    def _decision_level(self, dr: DecisionRequest, action) -> PermissionLevel:
        """Permission level for a fork decision (user policy: method forks self-decide).

        A decision whose text matches a *real* high-risk keyword (publish / submit
        / irreversible-delete / change-mainline / raise-claim-strength / ...) keeps
        its P3/P4 level and force-escalates — the AI can never bypass that. Only an
        otherwise-*unclassifiable* fork (``UNKNOWN`` → fail-safe P3) that the
        Executor credibly declared reversible is treated as a low-risk methodology
        decision (P2) and routed through the Supervisor's triage instead of an
        unconditional escalation.
        """
        base = classify_permission_level(action)
        if action.kind is ActionKind.UNKNOWN and self._is_reversible(dr.reversibility):
            return PermissionLevel.P2
        return base

    def _build_decision_request(self, args: dict) -> DecisionRequest:
        """Coerce request_decision args into a canonical DecisionRequest (R6.1).

        Missing optional fields get an honest ``(执行者未提供)`` placeholder rather
        than a fabricated value, so the Supervisor is never misled about what is
        actually known. Options default to a single "继续" option if absent.
        """
        _NP = "(执行者未提供)"
        raw_opts = args.get("options") or []
        options: list[Option] = []
        for i, o in enumerate(raw_opts):
            if isinstance(o, dict):
                oid = str(o.get("option_id") or chr(65 + i))
                desc = str(o.get("description") or "").strip()
            else:
                oid, desc = chr(65 + i), str(o).strip()
            if desc:
                options.append(Option(option_id=oid, description=desc))
        if not options:
            options = [Option(option_id="A", description="按执行者推荐方案继续")]

        ev = args.get("evidence_per_option")
        evidence = {str(k): str(v) for k, v in ev.items()} if isinstance(ev, dict) else {}

        return DecisionRequest(
            current_objective=str(args.get("current_objective") or self.task[:200] or _NP),
            completed=str(args.get("completed") or _NP),
            decision_to_make=str(args.get("decision_to_make") or "（未指定决策点）"),
            options=options,
            evidence_per_option=evidence,
            cost_and_duration=str(args.get("cost_and_duration") or _NP),
            reversibility=str(args.get("reversibility") or _NP),
            main_uncertainty=str(args.get("main_uncertainty") or _NP),
            recommended_choice=str(args.get("recommended_choice") or _NP),
            if_postponed=str(args.get("if_postponed") or _NP),
        )

    def _make_escalation_context(
        self,
        *,
        seq: int,
        kind: str,
        category: EscalationCategory,
        failure_category: str,
        what_happened: str,
        suggested_human_action: str,
        cause_signature: str,
        irreversible: bool = False,
    ) -> EscalationContext:
        """Build an EscalationContext with the project's fixed fields filled in.

        ``kind`` namespaces the task/checkpoint ids (e.g. ``"decision"`` /
        ``"round"``); ``seq`` is the cycle/round number. The resume checkpoint's
        ``session_id`` is uniformly ``auto-<project_id>`` so every escalation from
        the same project points at one resumable session.
        """
        return EscalationContext(
            project_id=self.project_id,
            task_id=f"{kind}-{seq}",
            failure_category=failure_category,
            what_happened=what_happened,
            what_completed=f"已完成 {seq} 轮执行",
            irreversible_occurred=irreversible,
            system_status="paused_awaiting_human",
            suggested_human_action=suggested_human_action,
            safe_resume_point=CheckpointRef(
                checkpoint_id=f"auto-{kind}-{seq}",
                session_id=f"auto-{self.project_id}",
                cycle_seq=seq,
            ),
            option_set=IncidentOptionSet.MVP,
            escalation_category=category,
            cause_signature=cause_signature,
        )

    def _raise_decision_incident(self, dr: DecisionRequest, level: PermissionLevel) -> str | None:
        """Raise a deduplicated Incident for an escalated fork decision."""
        try:
            ctx = self._make_escalation_context(
                seq=self._state.rounds_total,
                kind="decision",
                category=_LEVEL_TO_ESCALATION.get(level, EscalationCategory.PERMISSION_P3_DIRECTION),
                failure_category=f"decision_{level.value}",
                what_happened=f"方向性决策需人工确认：{dr.decision_to_make[:200]}",
                suggested_human_action=f"请就该决策拍板：{dr.decision_to_make[:200]}",
                cause_signature=f"decision:{dr.decision_to_make[:120]}",
                irreversible=level is PermissionLevel.P4,
            )
            return self._escalation_gateway.escalate_deduplicated(ctx).incident_id
        except Exception as exc:
            # Raising the Incident is best-effort — a gateway failure must not
            # abort the escalation itself (the human is still notified via the
            # escalation event). Surface it so it isn't silently lost.
            self._emit({"type": "warning",
                         "message": f"建事件单失败（不影响升级通知）：{exc}"})
            return None

    # ── public API ──────────────────────────────────────────────────────────
    def start(self) -> None:
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def stop(self) -> None:
        self._stop_event.set()

    def events(self):
        while True:
            ev = self._queue.get()
            if ev is None:
                break
            yield ev

    def inject_human_decision(self, decision: str) -> None:
        """Human responds to an escalation — resume or abort."""
        self._pending_human_decision = decision
        with self._inject_cond:
            self._inject_cond.notify_all()

    # ── event emission ──────────────────────────────────────────────────────
    def _emit(self, ev: dict) -> None:
        self._queue.put(ev)

    # ── usage accounting (real, from adapter responses) ───────────────────────
    def _record_usage(self, role: str, completion=None) -> None:
        """Count one model call for ``role``; add its tokens when the relay gave any.

        Honest accounting: a call is always counted (we know it happened); tokens
        are summed only from a Completion's ``raw["usage"]`` (the relay's real
        numbers) — never estimated, so the dashboard never shows a made-up figure.
        """
        st = self._state
        st.model_calls[role] = st.model_calls.get(role, 0) + 1
        usage = None
        raw = getattr(completion, "raw", None)
        if isinstance(raw, dict):
            usage = raw.get("usage")
        if isinstance(usage, dict):
            tot = usage.get("total_tokens")
            if isinstance(tot, (int, float)) and tot > 0:
                st.total_tokens += int(tot)
                st.tokens_known = True

    def _usage_snapshot(self) -> dict:
        """A serialisable snapshot of real usage for status/done events."""
        st = self._state
        calls = dict(st.model_calls)
        return {
            "model_calls": calls,
            "total_calls": sum(calls.values()),
            "tools_called": st.tools_called,
            "total_tokens": st.total_tokens if st.tokens_known else None,
            "budget_limit": self.budget_limit,
        }

    def _record_event(self, event_type: EventType, payload: dict, task_id: str = "") -> None:
        try:
            now = datetime.now(timezone.utc)
            ev = Event(
                event_id=str(uuid.uuid4()),
                project_id=self.project_id,
                task_id=task_id or "task",
                event_type=event_type,
                payload_json=payload,
                created_at=now,
                actor_type="control_plane",
                actor_id="autonomous",
                constitution_version=1,
                correlation_id=str(uuid.uuid4()),
                causation_id=None,
            )
            self._event_store.append(ev)
        except Exception:
            pass  # event logging is best-effort in the autonomous loop

    # ── main loop ───────────────────────────────────────────────────────────
    def _run(self) -> None:
        try:
            self._wire_db()
            self._autonomous_loop()
        except Exception as exc:
            self._emit({"type": "error", "message": str(exc)})
        finally:
            self._emit(None)

    def _recall_history(self) -> dict | None:
        """Summarise this project's prior work from the durable event stream.

        Returns ``None`` for a fresh project (no prior events). Otherwise returns
        ``{"prior_rounds": int, "summary": str}`` — a compact, chronological recap
        of what the project already did (executor steps + escalations) so the next
        Executor turn continues rather than restarts. The append-only event stream
        is the project's memory; this is how a reopened project is "摸得到".
        """
        if self._event_store is None:
            return None
        try:
            events = self._event_store.query(project_id=self.project_id)
        except Exception:
            return None
        if not events:
            return None

        steps: list[str] = []
        escalations: list[str] = []
        prior_rounds = 0
        for ev in events:
            payload = ev.payload_json or {}
            if ev.event_type == EventType.EXPERIMENT_COMPLETED:
                rnd = payload.get("round")
                if isinstance(rnd, int):
                    prior_rounds = max(prior_rounds, rnd)
                summary = str(payload.get("summary", "")).strip()
                if summary:
                    steps.append(f"- 第{rnd or '?'}轮执行：{summary[:300]}")
            elif ev.event_type == EventType.HUMAN_ESCALATED:
                reason = str(payload.get("reason", "")).strip()
                if reason:
                    escalations.append(f"- 曾升级人工：{reason[:200]}")

        if not steps and not escalations:
            return None

        parts: list[str] = []
        if steps:
            parts.append("【已完成的执行步骤】\n" + "\n".join(steps[-12:]))
        if escalations:
            parts.append("【历史升级记录】\n" + "\n".join(escalations[-6:]))
        return {"prior_rounds": prior_rounds, "summary": "\n\n".join(parts)}

    def _scan_inputs(self) -> list[str]:
        """List experiment-output files the user dropped into ``inputs/``.

        Returns workspace-relative paths (under ``inputs/``) for every file found,
        recursively, so the Executor can read the user's real results and cite
        them as evidence. Deterministic (sorted); best-effort (never raises).
        """
        root = getattr(self, "inputs_dir", None)
        if not root or not os.path.isdir(root):
            return []
        found: list[str] = []
        try:
            for dirpath, _dirs, files in os.walk(root):
                for fn in sorted(files):
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, root).replace(os.sep, "/")
                    found.append(rel)
        except OSError:
            return []
        return sorted(found)

    def _autonomous_loop(self) -> None:
        # Resume awareness: if this project's durable event stream already holds
        # prior work, summarise it so the first Executor turn continues the
        # project instead of restarting from scratch (项目"摸得到"、可续跑).
        history = self._recall_history()
        self._emit({"type": "status", "phase": "start",
                     "message": f"任务开始: {self.task[:120]}",
                     "budget_limit": self.budget_limit,
                     "workspace": self.workspace_dir,
                     "project_id": self.project_id,
                     "persistent": getattr(self, "persistent", False),
                     "backend": getattr(self, "backend", "?"),
                     "executor_model": self.executor_model,
                     "supervisor_model": getattr(self, "supervisor_model", "?")})
        # Surface the project's load-bearing anchors so the user sees the
        # constitution is in force (and the Verifier has something to check
        # claims against) — the cure for the "constitution silently empty" gap.
        if getattr(self, "central_question", "") or getattr(self, "primary_claim", ""):
            self._emit({"type": "constitution",
                         "central_question": self.central_question or "（未指定）",
                         "primary_claim": self.primary_claim or "（未指定）",
                         "field": getattr(self, "field", "") or "（未指定）",
                         "message": "已锚定核心问题与主张——承重结论将以此为基准复核，AI 不得偏离。"})
        if history:
            self._emit({"type": "resumed", "project_id": self.project_id,
                         "prior_rounds": history["prior_rounds"],
                         "message": f"接续已有项目「{self.project_id}」：此前已推进 "
                                    f"{history['prior_rounds']} 轮，从事件流恢复上下文。"})

        # Surface any experiment outputs the user dropped into inputs/ so the
        # Executor reads real results instead of inventing numbers (R: 你跑实验).
        input_files = self._scan_inputs()
        if input_files:
            self._emit({"type": "inputs_available", "files": input_files[:20],
                         "count": len(input_files),
                         "message": f"检测到 {len(input_files)} 个实验结果文件（inputs/），"
                                    f"执行者将读取它们作为证据。"})

        # Research-plan state: derived from the append-only event stream so a
        # reopened project resumes on the right stage (论文阶段规划器). On a fresh
        # project there is no plan yet — the Executor proposes one (propose_plan)
        # on the first turn; thereafter each turn is scoped to the current stage.
        self._plan_state = derive_plan_state(self._all_events())
        self._emit_plan_state()

        # A human directive (operator approved/redirected a paused escalation)
        # is recorded to the durable stream (R21.4) and surfaced; it is woven into
        # the first Executor turn by _build_round_prompt.
        if getattr(self, "human_directive", ""):
            self._record_event(EventType.HUMAN_DIRECTIVE_ADDED, {"directive": self.human_directive[:500]})
            self._emit({"type": "human_directive", "directive": self.human_directive[:500],
                         "message": f"已收到你的指示，将据此继续：{self.human_directive[:120]}"})

        for round_idx in range(1, self.max_rounds + 1):
            if self._stop_event.is_set():
                break

            # ═══ Executor phase ═══
            self._emit({"type": "round_start", "round": round_idx, "phase": "executor"})
            user_msg = self._build_round_prompt(round_idx, history, input_files)
            executor_result, round_claims = self._run_executor_phase(round_idx, user_msg)

            # ═══ Independent review phase (B') ═══
            # Any load-bearing claim the Executor asserted this round is routed
            # through the memoryless, evidence-firewalled, cross-model-family
            # Verifier BEFORE the Supervisor sees the work (防共同幻觉/claim 漂移).
            # ESCALATION → pause + Incident; CORRECTION → feed the directive back
            # to the next Executor round (R9.4 verify→revise loop); PROCEED → on.
            verify = self._review_claims(round_claims, round_idx)
            if verify == "ESCALATION":
                return
            if verify == "CORRECTION":
                if round_idx == self.max_rounds:
                    self._emit({"type": "done", "ok": False, "rounds": round_idx,
                                 "message": f"已达最大轮数({self.max_rounds})，独立复核仍要求修正承重结论"})
                    return
                continue  # next round re-runs the Executor with the correction directive

            # ═══ Supervisor phase ═══
            self._emit({"type": "round_phase", "round": round_idx, "phase": "supervisor",
                         "message": f"审查者评估中… (第 {round_idx} 轮)"})

            review_text = self._call_supervisor(executor_result)
            self._emit({"type": "review", "round": round_idx, "content": review_text})

            self._last_review = review_text
            self._state.rounds_total = round_idx
            self._emit({"type": "usage", **self._usage_snapshot()})

            if self._evaluate_round_end(round_idx, review_text):
                return

        self._emit({"type": "done", "ok": False, "rounds": self.max_rounds,
                     "message": "循环结束"})

    def _build_round_prompt(self, round_idx: int, history, input_files) -> str:
        """Build the Executor's user message for this round, scoped to the stage.

        Round 1 carries the task (+ resumed history + available inputs/ files);
        later rounds carry the Supervisor's feedback. The current research stage's
        directive is always prefixed so the Executor knows which milestone it is on
        (论文阶段规划器).
        """
        if round_idx == 1:
            user_msg = f"请完成以下任务:\n\n{self.task}"
            if history:
                user_msg = (
                    f"这是一个【已在进行中】的项目，下面是它此前的进展记录，"
                    f"请在此基础上继续推进，不要从零重做：\n\n{history['summary']}\n\n"
                    f"==== 本次任务/目标 ====\n{self.task}"
                )
            if input_files:
                listing = "\n".join(f"  - inputs/{f}" for f in input_files[:20])
                user_msg += (
                    f"\n\n==== 用户已放入的实验结果文件（inputs/）====\n{listing}\n"
                    f"如果任务需要实验数据，请先用 read_file 读取这些真实结果，"
                    f"并在 assert_claim 中引用它们作为证据（不要编造数字）。"
                )
        else:
            user_msg = (
                f"审查者反馈:\n\n{self._last_review}\n\n请根据反馈修正。原始任务: {self.task}"
            )
        if round_idx == 1 and getattr(self, "human_directive", ""):
            user_msg = (
                f"【用户指示（最高优先级，请优先遵循）】\n{self.human_directive}\n\n" + user_msg
            )
        return self._stage_prompt_prefix() + user_msg

    def _run_executor_phase(self, round_idx: int, user_msg: str) -> tuple[str, list[dict]]:
        """Run one Executor turn (tool loop) inside the workspace sandbox.

        Every tool call is gated through the Permission Gate; any ``assert_claim``
        is captured into ``round_claims`` for the independent-review phase. Returns
        ``(executor_result, round_claims)``.
        """
        tool_log: list[dict] = []
        round_claims: list[dict] = []

        def _on_tool_event(ev: dict) -> None:
            tool_log.append(ev)
            if ev["type"] == "tool_call":
                if ev["name"] == "assert_claim":
                    round_claims.append(dict(ev.get("args", {})))
                self._gate_tool_call(ev)
            self._emit(ev)

        messages: list[dict] = [
            {"role": "system", "content": _EXECUTOR_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        # All Executor tool file/command access is confined to the session
        # workspace (safety boundary): write_file/run_command/etc. cannot touch
        # anything outside self.workspace_dir.
        with sandbox_root(self.workspace_dir):
            try:
                executor_result = self._executor_adapter.tool_loop_invoke(
                    messages, OPENAI_TOOLS, max_turns=16, on_event=_on_tool_event,
                    on_tool_call=self._intercept_tool_call,
                )
            except Exception as exc:
                # Graceful degradation: a single Executor turn running out of tool
                # turns (or a transient relay error) must NOT abort the whole
                # project. Treat it as "this round didn't wrap up", surface a
                # warning, and let the loop continue — the next round resumes the
                # stage and can call complete_stage to wrap up.
                executor_result = (
                    f"（本轮执行者未能正常收尾：{exc}。已完成的工具操作仍生效；"
                    f"下一轮请基于已写入的文件继续，并尽快调用 complete_stage 收尾。）"
                )
                self._emit({"type": "warning",
                             "message": f"执行者本轮未收尾（{exc}），不影响已完成的工作，将继续下一轮。"})
        tools_used = sum(1 for e in tool_log if e["type"] == "tool_call")
        self._state.tools_called += tools_used
        self._record_usage("executor")  # one Executor model turn this round
        self._emit({"type": "executor_done", "round": round_idx,
                     "summary": executor_result[:800], "tools_used": tools_used})
        self._record_event(EventType.EXPERIMENT_COMPLETED, {
            "round": round_idx, "phase": "executor", "summary": executor_result[:500],
        })
        return executor_result, round_claims

    def _gate_tool_call(self, ev: dict) -> None:
        """Route one tool call through the Permission Gate; escalate P3/P4.

        A P2 (cost-bearing) tool needs a Task so the gate can create a budget
        reservation; the tools here are free (estimated_upper_bound=0) so a
        minimal Task lets the reservation succeed within budget while still
        recording the decision. P3/P4 still force-escalate; the gate verdict the
        AI cannot override remains the load-bearing control.
        """
        action_kind = TOOL_TO_ACTION_KIND.get(ev["name"], ActionKind.RUN_EXPERIMENT)
        action = Action(
            action_id=str(uuid.uuid4()),
            project_id=self.project_id,
            kind=action_kind,
            description=f"{ev['name']}: {json.dumps(ev.get('args', {}), ensure_ascii=False)[:200]}",
        )
        task = Task(
            task_id=f"tool-{ev['name']}",
            attempt_id=str(uuid.uuid4()),
            idempotency_key=str(uuid.uuid4()),
            side_effect_level=SideEffectLevel.PURE,
            side_effect_class=SideEffectClass.INTERNAL_STATE,
            state=TaskState.RUNNING,
        )
        verdict = self._permission_gate.gate(action, task=task).verdict
        if verdict.decision in ("ESCALATE_HUMAN", "REJECT"):
            self._emit({"type": "gate_blocked", "tool": ev["name"],
                         "level": verdict.level.value, "reason": verdict.reason})
            self._escalate_to_human(ev["name"], verdict)
        self._record_event(EventType.PERMISSION_DECIDED, {
            "tool": ev["name"], "args": ev.get("args", {}),
            "level": verdict.level.value, "decision": verdict.decision,
        })

    def _evaluate_round_end(self, round_idx: int, review_text: str) -> bool:
        """Decide whether the loop should stop after this round. Returns True to stop.

        With a research plan, completion is governed by the plan (all stages done),
        not a single round's Supervisor APPROVED — a per-round APPROVED just means
        "this round is acceptable; keep advancing the plan". Without a plan, the
        legacy behaviour holds: a Supervisor APPROVED ends the run.
        """
        st = getattr(self, "_plan_state", None)
        plan_driven = st is not None and st.has_plan
        if plan_driven:
            if st.finished:
                self._emit({"type": "done", "ok": True, "rounds": round_idx,
                             "message": "研究计划全部阶段已完成 ✓",
                             "tools_called": self._state.tools_called,
                             "events_recorded": self._state.rounds_total * 3})
                return True
            if review_text.upper().startswith("ESCALATE"):
                self._escalate_to_human("supervisor_decision", None)
                return True
            if round_idx == self.max_rounds:
                done, total = st.progress()
                self._emit({"type": "done", "ok": False, "rounds": round_idx,
                             "message": f"本次运行已达最大轮数({self.max_rounds})，"
                                        f"研究计划进度 {done}/{total}（再次开始本项目可继续推进）。"})
                return True
            return False  # keep advancing the plan

        # No plan (legacy behaviour): a Supervisor APPROVED ends the run.
        if review_text.upper().startswith("APPROVED"):
            self._emit({"type": "done", "ok": True, "rounds": round_idx,
                         "message": f"审查通过 ✓ — {review_text.replace('APPROVED:', '').strip()[:200]}",
                         "tools_called": self._state.tools_called,
                         "events_recorded": self._state.rounds_total * 3})
            return True
        if review_text.upper().startswith("ESCALATE"):
            self._escalate_to_human("supervisor_decision", None)
            return True
        if round_idx == self.max_rounds:
            self._emit({"type": "done", "ok": False, "rounds": round_idx,
                         "message": f"已达最大轮数({self.max_rounds})，最后审查: {review_text[:200]}"})
            return True
        return False  # REVISION_NEEDED → loop for another round

    # ── independent review (Verifier B') ─────────────────────────────────────
    def _review_claims(self, claims: list[dict], round_idx: int) -> str:
        """Independently verify the round's load-bearing claims (R5.5/R9.1/R9.4).

        Returns the aggregate disposition for the round:
        ``"PROCEED"`` (no claims, or all supported), ``"CORRECTION"`` (at least
        one claim needs revision — its directive is stored for the next round) or
        ``"ESCALATION"`` (a claim was contradicted / high-risk → paused + Incident).
        """
        if not claims:
            return "PROCEED"

        constitution = self._default_constitution()
        worst = "PROCEED"
        for idx, raw in enumerate(claims):
            statement = str(raw.get("statement", "")).strip()
            if not statement:
                continue
            try:
                level = ClaimLevel(str(raw.get("claim_level", "interpretation")))
            except ValueError:
                level = ClaimLevel.INTERPRETATION
            high_risk = bool(raw.get("high_risk", False))
            claim = ClaimUnderReview(
                claim_under_review=statement,
                claim_level=level,
                risk=ClaimRisk.HIGH if high_risk else ClaimRisk.LOW,
            )
            evidence, present_refs, missing_refs = self._evidence_from_claim_args(raw)
            stage_id = f"round-{round_idx}-claim-{idx}"
            self._emit({"type": "verify_start", "round": round_idx,
                         "statement": statement[:200], "high_risk": high_risk,
                         "evidence_present": present_refs[:8],
                         "evidence_missing": missing_refs[:8]})
            try:
                outcome = self._verification.verify_stage(
                    stage_id=stage_id,
                    claim=claim,
                    evidence=evidence,
                    constitution=constitution,
                    task_id=stage_id,
                    escalation_context=self._claim_escalation_context(round_idx, statement),
                )
                self._record_usage("verifier")  # one independent-review model call
            except EvidenceFirewallError as exc:
                # R30.6: cannot build a safe package → fail-safe escalation.
                self._emit({"type": "verify_result", "round": round_idx,
                             "disposition": "ESCALATION", "verdict": "evidence_firewall_refused",
                             "statement": statement[:200], "reason": exc.reason})
                self._escalate_to_human(f"证据防火墙拒绝复核该结论：{statement[:120]}", None)
                return "ESCALATION"

            disposition = outcome.disposition
            self._emit({"type": "verify_result", "round": round_idx,
                         "disposition": disposition, "verdict": outcome.verdict.verdict,
                         "statement": statement[:200],
                         "falsification_condition": outcome.verdict.falsification_condition[:300]})

            if disposition == "ESCALATION":
                incident_id = outcome.escalation.incident_id if outcome.escalation else None
                self._emit_escalation(
                    f"独立复核质疑承重结论：{statement[:120]}",
                    level="P3", irreversible=False,
                    message=f"⚠️ 独立复核（{outcome.verdict.verdict}）→ 需人工复核结论",
                    incident_id=incident_id,
                )
                self._record_event(EventType.HUMAN_ESCALATED, {
                    "reason": "verifier_escalation", "verdict": outcome.verdict.verdict,
                    "statement": statement[:200]})
                return "ESCALATION"

            if disposition == "CORRECTION":
                directive = outcome.correction_directive or (
                    f"独立复核判定 '{outcome.verdict.verdict}'，请补强证据后重述该结论：{statement}"
                )
                # Stored as the next round's feedback (verify→revise loop, R9.4).
                self._last_review = f"REVISION_NEEDED(独立复核): {directive}"
                worst = "CORRECTION"

        return worst

    def _evidence_from_claim_args(self, raw: dict) -> tuple[dict, list[str], list[str]]:
        """Map ``assert_claim`` args to the Evidence-Firewall whitelist mapping.

        Only the whitelisted evidence-sourced fields are forwarded; any narrative
        the model may have added is dropped here (the firewall would drop it too).
        Missing optional fields default to empty so the package is well-formed.

        Crucially, every file path the Executor cites in ``raw_evidence_references``
        is checked for *real existence inside the workspace sandbox*: a citation to
        a non-existent results file (a fabricated evidence path) is recorded as a
        known limitation so the Verifier sees the evidence gap rather than trusting
        the path. This closes the "made-up evidence reference" hole — the Executor
        cannot back a claim with files that aren't actually there (the user's real
        experiment outputs in the workspace, by contrast, verify as present).
        Returns ``(evidence, present_refs, missing_refs)``.
        """
        def _as_list(v) -> list:
            if v is None:
                return []
            return list(v) if isinstance(v, (list, tuple)) else [str(v)]

        summaries = raw.get("statistical_summaries") or {}
        clean_summaries: dict[str, float] = {}
        if isinstance(summaries, dict):
            for k, v in summaries.items():
                try:
                    clean_summaries[str(k)] = float(v)
                except (TypeError, ValueError):
                    continue

        refs = _as_list(raw.get("raw_evidence_references"))
        present_refs, missing_refs = self._partition_evidence_files(refs)
        limitations = _as_list(raw.get("known_limitations"))
        if missing_refs:
            limitations.append(
                "以下被引用为证据的文件在工作区中不存在（无法核实，按缺失证据处理）："
                + "、".join(missing_refs[:8])
            )
        return (
            {
                "raw_evidence_references": refs,
                "experiment_configs": _as_list(raw.get("experiment_configs")),
                "result_hashes": _as_list(raw.get("result_hashes")),
                "statistical_summaries": clean_summaries,
                "relevant_citations": _as_list(raw.get("relevant_citations")),
                "known_limitations": limitations,
                "requested_verdict_schema": {"verdict": "string"},
            },
            present_refs,
            missing_refs,
        )

    def _partition_evidence_files(self, refs: list[str]) -> tuple[list[str], list[str]]:
        """Split cited evidence references into (exist-in-workspace, missing).

        A reference is considered present only if it resolves to a real file/dir
        inside the workspace sandbox. Non-path-looking references (e.g. a citation
        string, a URL) are treated as present — this check targets fabricated
        *file* paths, not bibliographic citations.
        """
        present: list[str] = []
        missing: list[str] = []
        for ref in refs:
            r = str(ref).strip()
            if not r:
                continue
            # Heuristic: only treat path-like references as checkable files.
            looks_like_path = ("/" in r or "\\" in r or "." in os.path.basename(r))
            if not looks_like_path:
                present.append(r)
                continue
            candidate = r if os.path.isabs(r) else os.path.join(self.workspace_dir, r)
            if os.path.exists(candidate):
                present.append(r)
            else:
                missing.append(r)
        return present, missing


    def _claim_escalation_context(self, round_idx: int, statement: str) -> EscalationContext:
        """Dedup escalation context for a Verifier-escalated claim."""
        return self._make_escalation_context(
            seq=round_idx,
            kind="round",
            category=EscalationCategory.CLAIM_INTEGRITY,
            failure_category="verifier_escalation",
            what_happened=f"独立复核(B')判定该承重结论需人工关注：{statement[:200]}",
            suggested_human_action=f"请复核该被独立复核质疑的结论：{statement[:200]}",
            cause_signature=f"verifier:{statement[:120]}",
            irreversible=False,
        )

    # ── supervisor call ────────────────────────────────────────────────────
    def _call_supervisor(self, executor_result: str) -> str:
        from dual_ai_orchestrator.providers.interface import Prompt

        cwd = self.workspace_dir
        context = f"项目工作区: {cwd}\n原始任务: {self.task}\n\n执行者工作总结:\n{executor_result[:3000]}"
        try:
            comp = self._supervisor_adapter.invoke("supervisor", Prompt(system=_SUPERVISOR_SYSTEM, user=context))
            self._record_usage("supervisor", comp)
            return (comp.text or "").strip()
        except Exception as exc:
            # Fail-safe: a reviewer outage must NOT auto-approve unreviewed work.
            # Return REVISION so the loop keeps going without falsely marking the
            # round as passed (in plan mode the real gate is complete_stage's
            # review; in legacy mode this avoids a premature "done ok").
            self._emit({"type": "warning",
                         "message": f"审查者本轮调用失败（{exc}），未通过审查，将继续下一轮重试。"})
            return f"REVISION_NEEDED: 审查者暂时不可用（{exc}），本轮未通过审查。"

    # ── escalation ──────────────────────────────────────────────────────────
    def _emit_escalation(
        self,
        reason: str,
        *,
        level: str = "P3",
        irreversible: bool = False,
        message: str | None = None,
        incident_id: str | None = None,
    ) -> None:
        """Emit a single, uniformly-shaped escalation SSE event.

        Every human-escalation point (decision fork / claim review / stage
        handoff / gate block) routes through here so the event always carries the
        same fields — the front-end and any consumer can rely on the shape. The
        run-state fields (completed_rounds / tools_called) are filled from
        ``self._state`` so callers never drift on them.
        """
        ev = {
            "type": "escalation",
            "reason": reason,
            "level": level,
            "irreversible": irreversible,
            "message": message or f"⚠️ 需要人工决策: {reason}",
            "options": ["resume", "abort"],
            "completed_rounds": self._state.rounds_total,
            "tools_called": self._state.tools_called,
        }
        if incident_id is not None:
            ev["incident_id"] = incident_id
        self._emit(ev)

    def _escalate_to_human(self, context: str, verdict) -> None:
        is_p4 = verdict is not None and verdict.level.value == "P4"
        self._emit_escalation(
            context,
            level=verdict.level.value if verdict else "P3",
            irreversible=is_p4,
        )
        self._record_event(EventType.HUMAN_ESCALATED, {
            "reason": context,
            "level": verdict.level.value if verdict else "P3",
        })
