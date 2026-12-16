"""Multi-AI roundtable discussion driver (cross-family panel).

A lightweight, real-backend demonstration of this project's own philosophy -
*proposer / skeptical-PI / independent-reviewer* - applied to a real research
topic. It is deliberately simpler than the full Orchestrator cycle loop: a fixed
agenda of turns, each turn invoking one panel member's live adapter with its
persona prompt and the running transcript so members genuinely build on (and
push back against) one another.

The panel is intentionally **cross-model-family** (GPT-family relay + DeepSeek):
a heterogeneous skeptic / reviewer is exactly what the design asks for to resist
shared blind spots (R30.5). Nothing here runs during the offline test suite;
adapters are injectable so the driver logic is unit-tested without the network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from dual_ai_orchestrator.providers.interface import Prompt, ProviderAdapter, Role

__all__ = [
    "PanelMember",
    "DiscussionTurn",
    "run_discussion",
    "build_default_panel",
    "transcript_to_markdown",
]


@dataclass(frozen=True)
class PanelMember:
    """One discussant: a persona bound to a live :class:`ProviderAdapter`."""

    key: str
    display: str
    system_prompt: str
    adapter: ProviderAdapter
    role: Role = Role.EXECUTOR
    stateless: bool = False

    @property
    def model(self) -> str:
        return getattr(self.adapter, "model", getattr(self.adapter, "name", "?"))


@dataclass
class DiscussionTurn:
    """A single spoken turn in the discussion."""

    speaker: str
    model: str
    text: str
    error: str = ""


# Persona prompts for the three discussants ---------------------------------
_PROPOSER_PROMPT = (
    "你是【提案者A】,一位有品味、敢突破的资深研究者。你要提出有学术野心、能让评审眼前一亮的"
    "方案,拒绝堆模块、刷点数的俗套。表达精炼、有判断力,敢于指出'什么才是真问题'。请用中文。"
)
_SKEPTIC_PROMPT = (
    "你是【怀疑型PI·B】,一位挑剔但建设性的主研究者(由 DeepSeek 担纲,跨模型族独立视角)。"
    "你的职责【不是】附和,而是找出方案里俗套、过度声称、评测不公或站不住脚的地方,逼出更脱俗、"
    "更亮眼的角度,并提出必须回答的硬问题。请用中文,直接、犀利、但给得出可行方向。"
)
_REVIEWER_PROMPT = (
    "你是【独立复核C】,以顶会评审的视角做最后把关。你只看方案本身的可行性与说服力,挑出最致命的"
    "1-2 个硬伤,给出可落地的改进建议,并用一句话凝练这篇论文的定位与最大亮点。请用中文,务实、克制。"
)


def build_default_panel(*, timeout: float = 90.0, env_file: str | None = ".env") -> list[PanelMember]:
    """Build the default cross-family panel from the environment / ``.env``.

    Proposer + Reviewer run on the GPT-family relay; the skeptical PI runs on
    DeepSeek (cross-family independence). Imported lazily so this module has no
    import-time network or key dependency.
    """
    from dual_ai_orchestrator.providers.deepseek import load_deepseek_adapter
    from dual_ai_orchestrator.providers.freemodel import load_freemodel_config, make_adapter

    cfg = load_freemodel_config(env_file=env_file)
    proposer = make_adapter(cfg, name="A-提案者", model=cfg.executor_model, timeout=timeout)
    reviewer = make_adapter(cfg, name="C-复核者", model=cfg.supervisor_model, timeout=timeout)
    skeptic = load_deepseek_adapter(name="B-怀疑型PI", timeout=timeout, env_file=env_file)
    return [
        PanelMember("A", "提案者A", _PROPOSER_PROMPT, proposer, role=Role.EXECUTOR),
        PanelMember("B", "怀疑型PI·B", _SKEPTIC_PROMPT, skeptic, role=Role.SUPERVISOR),
        PanelMember(
            "C", "独立复核C", _REVIEWER_PROMPT, reviewer, role=Role.VERIFIER, stateless=True
        ),
    ]


def _transcript_text(turns: list[DiscussionTurn]) -> str:
    if not turns:
        return "(暂无,你是第一位发言者)"
    return "\n\n".join(f"【{t.speaker}】:\n{t.text}" for t in turns if not t.error)


def _ask(member: PanelMember, instruction: str, turns: list[DiscussionTurn]) -> DiscussionTurn:
    user = (
        f"{instruction}\n\n"
        f"【目前的讨论记录】\n{_transcript_text(turns)}"
    )
    prompt = Prompt(system=member.system_prompt, user=user)
    try:
        completion = member.adapter.invoke(member.role, prompt, stateless=member.stateless)
        return DiscussionTurn(member.display, member.model, (completion.text or "").strip())
    except Exception as exc:  # noqa: BLE001 - one member failing must not abort the panel
        return DiscussionTurn(member.display, member.model, "", error=str(exc))


def run_discussion(
    topic: str,
    *,
    panel: list[PanelMember],
    rounds: int = 2,
    on_turn: "Callable[[DiscussionTurn], None] | None" = None,
    before_speaker: "Callable[[PanelMember], list[DiscussionTurn] | None] | None" = None,
) -> list[DiscussionTurn]:
    """Run a proposer -> skeptic <-> proposer -> reviewer discussion.

    ``rounds`` controls how many proposer<->skeptic critique exchanges happen
    before the independent reviewer's closing pass (minimum 1).

    Optional hooks (both default to no-op so existing callers are unaffected):

    * ``on_turn(turn)`` is called after every turn is produced - used to stream
      the discussion live instead of only returning at the end.
    * ``before_speaker(member)`` is called immediately before a member speaks; it
      may return a list of human-injected turns to splice into the transcript
      first (this is how a human participates mid-discussion). It is also a
      convenient place to publish a "X 正在思考..." status.
    """
    if len(panel) < 3:
        raise ValueError("讨论面板至少需要 3 位成员(提案者/怀疑型PI/复核者)。")
    proposer, skeptic, reviewer = panel[0], panel[1], panel[2]
    rounds = max(1, rounds)
    turns: list[DiscussionTurn] = []

    def _do(member: PanelMember, instruction: str) -> None:
        if before_speaker is not None:
            for injected in before_speaker(member) or []:
                turns.append(injected)
                if on_turn is not None:
                    on_turn(injected)
        turn = _ask(member, instruction, turns)
        turns.append(turn)
        if on_turn is not None:
            on_turn(turn)

    _do(
        proposer,
        f"请围绕这条主线提出论文的核心方案:**{topic}**。"
        "说清楚:真问题是什么、核心创新点(为何脱俗)、技术路线(识别→迁移→评价如何打通)、"
        "以及为什么这能做得亮眼、高质量。",
    )
    for i in range(rounds):
        _do(
            skeptic,
            f"这是第 {i + 1} 轮审视。请犀利指出当前方案的俗套点、过度声称、评测不公或可行性风险,"
            "并提出能让它更脱俗亮眼的具体角度与必须回答的硬问题。",
        )
        _do(
            proposer,
            f"请正面回应【怀疑型PI·B】第 {i + 1} 轮的质疑,给出修订后的方案"
            "(更聚焦的创新点、更公平的评测设计、对硬问题的回答)。",
        )
    _do(
        reviewer,
        "作为独立复核,请挑出最致命的 1-2 个硬伤、给出可落地改进建议,"
        "并用一句话凝练这篇论文的定位与最大亮点。",
    )
    return turns


def transcript_to_markdown(topic: str, turns: list[DiscussionTurn]) -> str:
    """Render a discussion transcript as readable Markdown."""
    lines = [f"# 多 AI 圆桌讨论:{topic}", ""]
    for i, t in enumerate(turns, 1):
        head = f"## {i}. {t.speaker}（{t.model}）"
        body = t.text if not t.error else f"_（该轮调用失败:{t.error}）_"
        lines += [head, "", body, ""]
    return "\n".join(lines)
