"""Project progress report — render the append-only event stream as Markdown.

A reader-facing summary of "what AiViber did on my behalf": the research plan and
its progress, completed stages, governed decisions, independent-review verdicts,
human escalations, and load-bearing claims. This is pure, deterministic
projection over the event stream (no AI, no network), so it is fully testable and
reflects exactly what is durably recorded — the antidote to "I left it running,
what happened?".

Used by the web ``/api/report`` endpoint; also importable for CLI/tests.
"""

from __future__ import annotations

from typing import Any, Iterable

from dual_ai_orchestrator.cognitive_plane.research_plan import derive_plan_state

__all__ = ["build_markdown_report"]


def _et(ev: Any) -> str:
    et = getattr(ev, "event_type", None)
    return str(getattr(et, "value", et) or "")


def _payload(ev: Any) -> dict:
    return getattr(ev, "payload_json", None) or {}


def _created(ev: Any) -> str:
    c = getattr(ev, "created_at", None)
    if c is None:
        return ""
    try:
        return c.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(c)[:16]


def build_markdown_report(project_id: str, events: Iterable[Any], *, task: str = "") -> str:
    """Render a Markdown progress report for ``project_id`` from its events.

    Deterministic: same events → same report. Sections are omitted when empty so
    a fresh project yields a short, honest report rather than empty scaffolding.
    """
    events = list(events)
    lines: list[str] = []
    lines.append(f"# 项目进展报告 — {project_id}")
    if task:
        lines.append(f"\n**任务**：{task}")
    lines.append(f"\n**事件总数**：{len(events)}")

    # --- research plan -----------------------------------------------------
    plan_state = derive_plan_state(events)
    if plan_state.has_plan:
        done, total = plan_state.progress()
        cur = plan_state.current_stage
        lines.append("\n## 研究计划进度")
        lines.append(f"\n进度：**{done}/{total}**"
                     + ("（全部完成 ✓）" if plan_state.finished
                        else f"，当前阶段：**{cur.title}**" if cur else ""))
        lines.append("")
        for s in plan_state.plan.stages:
            mark = "x" if s.stage_id in plan_state.completed_stage_ids else " "
            cur_mark = " ◀ 进行中" if (cur and s.stage_id == cur.stage_id) else ""
            human = " _(你来跑实验)_" if s.needs_human else ""
            lines.append(f"- [{mark}] **{s.title}**{human}{cur_mark} — {s.goal}")

    # --- buckets -----------------------------------------------------------
    stages_done: list[str] = []
    decisions: list[str] = []
    escalations: list[str] = []
    verdicts: list[str] = []
    exp_steps: list[str] = []

    for ev in events:
        et = _et(ev)
        p = _payload(ev)
        ts = _created(ev)
        if et == "STAGE_COMPLETED":
            handoff = "（交付实验方案，等你运行）" if p.get("handoff") == "human" else ""
            stages_done.append(f"- `{ts}` {p.get('stage_id', '?')} {handoff}")
        elif et == "PERMISSION_DECIDED" and p.get("decision"):
            decisions.append(
                f"- `{ts}` {p.get('decision', '')[:120]} "
                f"→ 级别 {p.get('level', '?')} / {p.get('triage', '?')}"
            )
        elif et == "HUMAN_ESCALATED":
            reason = p.get("reason") or p.get("statement") or "(未注明)"
            escalations.append(f"- `{ts}` {str(reason)[:160]}")
        elif et in ("DECISION_APPROVED", "EVIDENCE_REQUIRED"):
            v = p.get("verdict", "")
            stage = p.get("stage_id", "")
            if v:
                verdicts.append(f"- `{ts}` [{stage}] 独立复核裁定：**{v}**")
        elif et == "EXPERIMENT_COMPLETED":
            summary = str(p.get("summary", "")).strip()
            if summary:
                rnd = p.get("round", "?")
                exp_steps.append(f"- `{ts}` 第{rnd}轮：{summary[:160]}")

    if stages_done:
        lines.append("\n## 已完成阶段")
        lines.append("")
        lines.extend(stages_done)
    if decisions:
        lines.append("\n## 治理决策（AI 替你裁定 / 升级）")
        lines.append("")
        lines.extend(decisions)
    if verdicts:
        lines.append("\n## 独立复核裁定")
        lines.append("")
        lines.extend(verdicts)
    if escalations:
        lines.append("\n## 升级给你的节点")
        lines.append("")
        lines.extend(escalations)
    if exp_steps:
        lines.append("\n## 执行步骤记录")
        lines.append("")
        lines.extend(exp_steps[-20:])

    if not (plan_state.has_plan or stages_done or decisions or verdicts or escalations or exp_steps):
        lines.append("\n_这个项目还没有产生可报告的进展。_")

    return "\n".join(lines) + "\n"
