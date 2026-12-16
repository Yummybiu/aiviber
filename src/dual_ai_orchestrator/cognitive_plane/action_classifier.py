"""Heuristic decision-text → ActionKind classifier (shared, neutral layer).

Maps a free-text decision / action description to a deterministic
:class:`~dual_ai_orchestrator.control_plane.permission_gate.ActionKind` via a
keyword table, so the PermissionGate can classify P0-P4 for an
otherwise-unstructured request. Unmatched text falls back to
:attr:`ActionKind.UNKNOWN`, which ``classify_permission_level`` maps to **P3**
(R31.13 fail-safe: bias unrecognised actions toward forced escalation).

This lives in the cognitive plane (neutral) so both the MCP bridge
(``app/mcp_server.py``) and the autonomous cycle driver
(``cognitive_plane/autonomous_driver.py``) reuse one classifier rather than
duplicating keyword lists. It performs no AI call and is pure / deterministic.
"""

from __future__ import annotations

from dual_ai_orchestrator.control_plane.permission_gate import ActionKind

__all__ = ["classify_action_kind", "KEYWORD_RULES"]

#: 关键词 → ActionKind 映射表（启发式）。顺序即优先级：P4 > P3 > P2 > P1 > P0。
#: 未命中降级为 UNKNOWN（classify_permission_level fail-safe → P3，R31.13）。
KEYWORD_RULES: tuple[tuple[ActionKind, tuple[str, ...]], ...] = (
    # P4 — 不可逆 / 对外 / 无条件升级
    (ActionKind.PUBLISH_EXTERNAL, ("publish", "发布", "对外公开", "公开发表")),
    (ActionKind.PAPER_SUBMISSION, ("submit paper", "投稿", "提交论文", "submission")),
    (ActionKind.SEND_EMAIL_TO_AUTHOR_OR_EDITOR, ("send email", "发送邮件", "发邮件", "email the")),
    (ActionKind.IRREVERSIBLE_DELETE, ("delete permanently", "永久删除", "删除原始数据", "删除结果文件", "rm -rf")),
    (ActionKind.PURCHASE_TOPUP, ("purchase", "充值", "购买", "top up", "topup")),
    (
        ActionKind.MODIFY_PROTECTED_CONSTITUTION_FIELD,
        ("central_question", "primary_claim", "publication_target", "ethics_policy", "修改宪法", "受保护字段"),
    ),
    # P3 — 改变 Claim_Tree 拓扑 / 已承诺方向
    (ActionKind.ABANDON_RESEARCH_DIRECTION, ("abandon", "放弃方向", "放弃研究", "drop direction")),
    (ActionKind.CHANGE_PAPER_MAINLINE, ("change direction", "换主线", "改主线", "切换主线", "change mainline")),
    (ActionKind.REMOVE_OR_DISABLE_BASELINE, ("drop baseline", "remove baseline", "删除baseline", "停用baseline", "移除基线")),
    (ActionKind.RAISE_CLAIM_STRENGTH, ("raise claim", "上调claim", "强化结论", "提升论断强度")),
    (ActionKind.ELEVATE_PHENOMENON_TO_CONCLUSION, ("现象上升为结论", "elevate to conclusion", "提升为结论")),
    # P2 — 计费 / 采证据 / 可逆有版本中间产物
    (ActionKind.RUN_EXPERIMENT, ("run experiment", "跑实验", "运行实验", "执行实验")),
    (ActionKind.CALL_MODEL, ("call model", "调模型", "调用模型", "推理调用")),
    (ActionKind.DOWNLOAD_PUBLIC_DATA, ("download", "下载数据", "下载公开", "获取数据集")),
    (ActionKind.ADD_BASELINE_OR_EXPERIMENT, ("add baseline", "新增baseline", "新增实验", "add experiment")),
    (ActionKind.CREATE_OR_UPDATE_DRAFT, ("create draft", "更新草稿", "起草", "写草稿", "update draft")),
    # P1 — 本地可逆修改
    (ActionKind.EDIT_LOCAL_FILE, ("edit file", "write file", "create file", "改文件", "写文件", "创建文件", "修改代码")),
    # P0 — 只读
    (ActionKind.READ_ARTIFACT, ("read", "query", "view", "list", "读取", "查看", "查询", "列出")),
)


def classify_action_kind(decision_to_make: str) -> ActionKind:
    """从决策/动作描述文本推断 :class:`ActionKind`（确定性启发式）。

    未命中任何关键词的降级为 :attr:`ActionKind.UNKNOWN`（→ P3 fail-safe）。
    """
    text = decision_to_make.lower()
    for kind, keywords in KEYWORD_RULES:
        for kw in keywords:
            if kw.lower() in text:
                return kind
    return ActionKind.UNKNOWN
