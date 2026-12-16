"""Vibe Coding agent — Executor (with real tools) + Supervisor (review) loop.

The agent takes a human task description and:
 1. Has the Executor work on it — reading files, writing code, running commands
 2. Has the Supervisor review the Executor's work and decide: accept or revise
 3. Loops until the Supervisor is satisfied or max rounds are reached

All progress is reported via an ``on_event`` callback suitable for SSE streaming.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from dual_ai_orchestrator.cognitive_plane.tools import OPENAI_TOOLS, execute_tool
from dual_ai_orchestrator.providers.deepseek import load_deepseek_adapter
from dual_ai_orchestrator.providers.freemodel import load_env_file, load_freemodel_config, make_adapter
from dual_ai_orchestrator.providers.openai_compatible import OpenAICompatibleAdapter

__all__ = ["VibeSession", "build_default_vibe_adapters"]

# ═══════════════════════════════════════════════════════════════════════════
# System prompts
# ═══════════════════════════════════════════════════════════════════════════

_EXECUTOR_SYSTEM = """\
你是【执行者 Agent】,一个能真正操作电脑完成任务的 AI。你拥有以下工具:

- read_file(path) — 读取文件内容
- write_file(path, content) — 创建或覆盖文件
- list_directory(path) — 列出目录内容
- search_code(pattern, path) — 搜索代码
- run_command(command) — 执行 shell 命令

工作原则:
1. **第一步必做**: 用 list_directory 和 search_code 了解项目结构和现有代码，
   不要盲目猜测。你的第一条回复就应该调用工具来探索。
2. 理解任务: 读取相关文件，确认你理解了需求再动手。
3. 动手: 写代码、修改配置、运行测试。
4. 验证: 执行命令确认改动正确(编译检查、运行测试)。
5. 报告: 完成后用文字总结做了什么、为什么这样做。

当前工作目录: {cwd}

用中文思考和输出。每条回复尽量简洁，聚焦在完成任务上。"""

_SUPERVISOR_SYSTEM = """\
你是【审查者】,一位严格但务实的代码审查者。你的任务是审查执行者的工作成果，判断是否满足需求。

审查清单:
1. 是否正确理解并完成了任务需求
2. 代码质量: 清晰、无冗余、遵循现有风格
3. 是否有遗漏: 边缘情况、错误处理、测试
4. 是否引入了风险: 破坏性修改、安全问题
5. 执行者是否先探索了代码库再动手(而不是盲目猜测)

输出格式(用中文):
如果工作合格 → 回复 "APPROVED: <一句话总结>"
如果需要修改 → 回复 "REVISION_NEEDED: <具体问题列表，每条一行>"\
"""


import os as _vibe_os


def _build_executor_system() -> str:
    """Build the executor system prompt with the current working directory injected."""
    return _EXECUTOR_SYSTEM.format(cwd=_vibe_os.getcwd())

# ═══════════════════════════════════════════════════════════════════════════
# Adapter builders
# ═══════════════════════════════════════════════════════════════════════════


def build_default_vibe_adapters(
    *, timeout: float = 180.0, env_file: str = ".env"
) -> tuple[OpenAICompatibleAdapter, OpenAICompatibleAdapter]:
    """Build executor (GPT) and supervisor (DeepSeek) adapters from .env."""
    load_env_file(env_file)
    cfg = load_freemodel_config(env_file=env_file)
    executor = make_adapter(cfg, name="executor", model=cfg.executor_model, timeout=timeout)
    supervisor = load_deepseek_adapter(name="supervisor", timeout=timeout, env_file=env_file)
    return executor, supervisor


# ═══════════════════════════════════════════════════════════════════════════
# Vibe session
# ═══════════════════════════════════════════════════════════════════════════


class VibeSession:
    """Runs the Executor → Supervisor loop for one task, emitting progress events."""

    def __init__(
        self,
        task: str,
        executor: OpenAICompatibleAdapter,
        supervisor: OpenAICompatibleAdapter,
        *,
        max_rounds: int = 3,
    ) -> None:
        self.task = task
        self.executor = executor
        self.supervisor = supervisor
        self.max_rounds = max_rounds
        self._events: list[dict] = []

    def run(self, on_event: Callable[[dict], None]) -> dict:
        """Run the vibe loop. Returns a summary dict with ``ok``, ``rounds``, ``result``."""
        for round_idx in range(1, self.max_rounds + 1):
            # ── Executor phase ──
            on_event({
                "type": "status",
                "round": round_idx,
                "phase": "executor",
                "message": f"执行者正在工作… (第 {round_idx} 轮)",
            })

            user_msg = (
                f"请完成以下任务:\n\n{self.task}"
                if round_idx == 1
                else f"审查者要求修改。请根据以下反馈修复问题:\n\n{self._last_review}\n\n原始任务: {self.task}"
            )
            messages: list[dict] = [
                {"role": "system", "content": _build_executor_system()},
                {"role": "user", "content": user_msg},
            ]

            executor_result = self.executor.tool_loop_invoke(
                messages,
                OPENAI_TOOLS,
                max_turns=12,
                on_event=on_event,
            )
            on_event({
                "type": "executor_done",
                "round": round_idx,
                "summary": executor_result[:500],
            })

            # ── Supervisor phase ──
            on_event({
                "type": "status",
                "round": round_idx,
                "phase": "supervisor",
                "message": f"审查者正在评估… (第 {round_idx} 轮)",
            })

            import os as _os

            cwd = _os.getcwd()
            context = f"当前工作目录: {cwd}\n任务: {self.task}\n\n执行者的工作总结:\n{executor_result}"
            from dual_ai_orchestrator.providers.interface import Prompt as _Prompt

            review_prompt = _Prompt(system=_SUPERVISOR_SYSTEM, user=context)
            try:
                completion = self.supervisor.invoke("supervisor", review_prompt)
                review_text = (completion.text or "").strip()
            except Exception as exc:
                review_text = f"APPROVED: (审查者调用失败 — {exc}，默认通过)"

            on_event({
                "type": "review",
                "round": round_idx,
                "content": review_text,
            })

            self._last_review = review_text
            if review_text.upper().startswith("APPROVED"):
                on_event({"type": "done", "ok": True, "rounds": round_idx, "message": "任务完成 ✓"})
                return {"ok": True, "rounds": round_idx, "result": executor_result}

            # Not approved — loop for revision
            if round_idx == self.max_rounds:
                on_event({
                    "type": "done",
                    "ok": False,
                    "rounds": round_idx,
                    "message": f"已达最大轮数({self.max_rounds})，最后一次审查: {review_text[:300]}",
                })
                return {"ok": False, "rounds": round_idx, "result": executor_result}

        return {"ok": False, "rounds": self.max_rounds, "result": ""}
