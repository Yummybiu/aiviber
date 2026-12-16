"""Research-plan model + event-stream-derived plan state (论文阶段规划器).

The web Auto tab drives a project 0→100 along a sequence of research stages
(综述 → 方法 → 实验设计 → [你跑实验] → 分析 → 成文 → 修订). The plan itself is
*proposed by the AI* at project start (the user may adjust it) and then advances
stage-by-stage; advancing past a stage requires the AI to declare it complete and
that declaration to clear the independent review (复核把关). A stage flagged
``needs_human`` (the experiment stage) hands off to the user — the AI delivers an
experiment plan, the loop pauses, the user runs it and drops results into
``inputs/``, then resumes.

This module is **pure, deterministic cognitive-plane glue**: it holds the plan
data model and *derives* the current plan state from the append-only event stream
(``PLAN_CREATED`` / ``STAGE_COMPLETED``), so a reopened project recovers exactly
which stage it is on without any separate, drift-prone state file. It performs no
AI call and no persistence itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

__all__ = [
    "ResearchStage",
    "ResearchPlan",
    "PlanState",
    "DEFAULT_STAGE_TEMPLATE",
    "plan_from_proposal",
    "derive_plan_state",
]


@dataclass(frozen=True)
class ResearchStage:
    """One milestone in a paper's 0→100 progression."""

    stage_id: str
    title: str
    goal: str
    #: When true the stage hands off to the human (the experiment stage): the AI
    #: delivers a plan, the loop pauses for the user to run it and drop results
    #: into ``inputs/``, then the project resumes.
    needs_human: bool = False

    def to_dict(self) -> dict:
        return {
            "stage_id": self.stage_id,
            "title": self.title,
            "goal": self.goal,
            "needs_human": self.needs_human,
        }

    @staticmethod
    def from_dict(d: dict) -> "ResearchStage":
        return ResearchStage(
            stage_id=str(d.get("stage_id") or d.get("title") or "stage"),
            title=str(d.get("title") or d.get("stage_id") or "阶段"),
            goal=str(d.get("goal") or ""),
            needs_human=bool(d.get("needs_human", False)),
        )


@dataclass(frozen=True)
class ResearchPlan:
    """An ordered sequence of research stages."""

    stages: tuple[ResearchStage, ...]

    def to_list(self) -> list[dict]:
        return [s.to_dict() for s in self.stages]

    @staticmethod
    def from_list(items: Iterable[dict]) -> "ResearchPlan":
        return ResearchPlan(tuple(ResearchStage.from_dict(d) for d in items))

    def index_of(self, stage_id: str) -> int:
        for i, s in enumerate(self.stages):
            if s.stage_id == stage_id:
                return i
        return -1


@dataclass
class PlanState:
    """Derived view of where the project is along its plan."""

    plan: ResearchPlan | None
    completed_stage_ids: list[str] = field(default_factory=list)
    #: The first not-yet-completed stage, or ``None`` when the plan is finished
    #: or no plan exists yet.
    current_stage: ResearchStage | None = None
    finished: bool = False

    @property
    def has_plan(self) -> bool:
        return self.plan is not None and bool(self.plan.stages)

    def progress(self) -> tuple[int, int]:
        total = len(self.plan.stages) if self.plan else 0
        return (len(self.completed_stage_ids), total)


#: The default paper-writing stage template the AI is asked to adapt; also the
#: fallback when the AI's proposal can't be parsed. The experiment stage is the
#: human-handoff point (你跑实验).
DEFAULT_STAGE_TEMPLATE: tuple[ResearchStage, ...] = (
    ResearchStage("survey", "文献综述", "梳理相关工作，定位研究空白与可借鉴方法"),
    ResearchStage("method", "方法设计", "设计核心方法与技术路线，明确创新点"),
    ResearchStage("experiment_design", "实验设计", "设计实验方案：数据集、基线、指标、消融"),
    ResearchStage("run_experiment", "运行实验（你来跑）",
                  "AI 交付详细实验方案后挂起；你运行实验并把结果放入 inputs/", needs_human=True),
    ResearchStage("analysis", "结果分析", "读取 inputs/ 真实结果，分析、做出有证据支撑的结论"),
    ResearchStage("writing", "论文成文", "撰写正文各章节，组织成连贯的论文初稿"),
    ResearchStage("revision", "修订完善", "复核全文一致性、补强论证、打磨表达"),
)


def plan_from_proposal(proposal: Any) -> ResearchPlan:
    """Build a :class:`ResearchPlan` from an AI proposal (list of stage dicts).

    Falls back to :data:`DEFAULT_STAGE_TEMPLATE` when the proposal is empty or
    malformed, so the project always has a usable plan.
    """
    if isinstance(proposal, dict):
        proposal = proposal.get("stages")
    if not isinstance(proposal, (list, tuple)) or not proposal:
        return ResearchPlan(DEFAULT_STAGE_TEMPLATE)
    stages: list[ResearchStage] = []
    seen: set[str] = set()
    for i, item in enumerate(proposal):
        if not isinstance(item, dict):
            continue
        stage = ResearchStage.from_dict(item)
        sid = stage.stage_id
        # de-duplicate stage ids so derivation stays unambiguous
        if sid in seen:
            sid = f"{sid}-{i}"
            stage = ResearchStage(sid, stage.title, stage.goal, stage.needs_human)
        seen.add(sid)
        stages.append(stage)
    if not stages:
        return ResearchPlan(DEFAULT_STAGE_TEMPLATE)
    return ResearchPlan(tuple(stages))


def derive_plan_state(events: Iterable[Any]) -> PlanState:
    """Derive the current :class:`PlanState` from the append-only event stream.

    Reads the latest ``PLAN_CREATED`` payload (``stages``) to reconstruct the
    plan, and every ``STAGE_COMPLETED`` payload (``stage_id``) to know which
    stages are done. The current stage is the first plan stage not yet completed;
    when all are complete the plan is ``finished``. Robust to events whose
    ``event_type`` is an enum or a bare string.
    """
    plan: ResearchPlan | None = None
    completed: list[str] = []
    completed_set: set[str] = set()

    for ev in events:
        et = getattr(ev, "event_type", None)
        et_val = getattr(et, "value", et)
        payload = getattr(ev, "payload_json", None) or {}
        if et_val == "PLAN_CREATED":
            stages = payload.get("stages")
            if stages:
                plan = ResearchPlan.from_list(stages)
        elif et_val == "STAGE_COMPLETED":
            sid = payload.get("stage_id")
            if sid and sid not in completed_set:
                completed_set.add(sid)
                completed.append(str(sid))

    if plan is None:
        return PlanState(plan=None)

    current: ResearchStage | None = None
    for s in plan.stages:
        if s.stage_id not in completed_set:
            current = s
            break
    finished = current is None
    # keep only completed ids that belong to the plan, in plan order
    ordered_completed = [s.stage_id for s in plan.stages if s.stage_id in completed_set]
    return PlanState(
        plan=plan,
        completed_stage_ids=ordered_completed,
        current_stage=current,
        finished=finished,
    )
