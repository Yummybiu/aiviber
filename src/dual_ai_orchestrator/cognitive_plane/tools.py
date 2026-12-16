"""Real tools the Executor agent can call — file I/O, shell, search.

Every tool has:
 * an OpenAI function-calling schema (name / description / parameters)
 * a Python callable that performs the action
 * a permission level for routing through :class:`PermissionGate`

Tools are designed to be safe: the workspace is bounded to the project root,
destructive commands are gated, and all invocations are logged.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

# ═══════════════════════════════════════════════════════════════════════════
# Workspace sandbox — confine file/command tools to a single root directory
# ═══════════════════════════════════════════════════════════════════════════
#
# When a sandbox root is active, every file/dir path the Executor passes is
# resolved *relative to that root* and any path that escapes it (via .. or an
# absolute path pointing elsewhere) is rejected. This is the load-bearing safety
# boundary that lets a real, tool-using AI write files autonomously without being
# able to touch anything outside the project workspace it was given.
#
# The root is stored thread-locally so concurrent sessions don't bleed into each
# other; when no root is set the tools fall back to the legacy CWD-relative
# behaviour (used by the local Vibe panel where the human drives every step).

_sandbox = threading.local()


class SandboxViolation(Exception):
    """Raised when a tool path attempts to escape the active workspace root."""


def get_sandbox_root() -> str | None:
    return getattr(_sandbox, "root", None)


@contextmanager
def sandbox_root(root: str):
    """Confine all tool file/dir/command access to *root* for the duration."""
    abs_root = os.path.normpath(os.path.abspath(root))
    os.makedirs(abs_root, exist_ok=True)
    prev = getattr(_sandbox, "root", None)
    _sandbox.root = abs_root
    try:
        yield abs_root
    finally:
        _sandbox.root = prev


def _resolve(path: str | None) -> str:
    """Resolve *path* for a tool call, honouring the active sandbox root.

    Without a sandbox root, behaves like the legacy ``abspath`` (CWD-relative).
    With a root, a relative path is taken relative to the root and an absolute /
    ``..`` path that resolves outside the root raises :class:`SandboxViolation`.
    """
    root = get_sandbox_root()
    if root is None:
        return os.path.normpath(os.path.abspath(path or "."))
    raw = path or "."
    base = raw if os.path.isabs(raw) else os.path.join(root, raw)
    resolved = os.path.normpath(os.path.abspath(base))
    if resolved != root and not resolved.startswith(root + os.sep):
        raise SandboxViolation(
            f"路径越界：'{path}' 解析到工作区 {root} 之外，已拒绝"
        )
    return resolved


def _command_cwd() -> str:
    """Working directory for run_command — the sandbox root when set, else CWD."""
    return get_sandbox_root() or os.getcwd()


# ═══════════════════════════════════════════════════════════════════════════
# Tool registry
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema
    fn: Callable[..., str]
    # permission metadata
    is_readonly: bool = True
    is_destructive: bool = False


def _tool_read_file(path: str) -> str:
    """Read *path* (relative to the workspace root) and return its contents."""
    try:
        safe = _resolve(path)
        with open(safe, "r", encoding="utf-8", errors="replace") as fh:
            content = fh.read()
        if len(content) > 80000:
            content = content[:80000] + "\n... [truncated]"
        return content
    except SandboxViolation as exc:
        return f"[错误] {exc}"
    except FileNotFoundError:
        return f"[错误] 文件不存在: {path}"
    except PermissionError:
        return f"[错误] 无权限读取: {path}"
    except IsADirectoryError:
        # fallback: list the directory instead
        return _tool_list_directory(path)
    except Exception as exc:
        return f"[错误] 读取文件失败: {exc}"


def _tool_write_file(path: str, content: str) -> str:
    """Write *content* to *path* (creates parent dirs if needed)."""
    try:
        safe = _resolve(path)
        os.makedirs(os.path.dirname(safe) or ".", exist_ok=True)
        with open(safe, "w", encoding="utf-8") as fh:
            fh.write(content)
        size = len(content.encode("utf-8"))
        return f"[成功] 已写入 {path} ({size} 字节)"
    except SandboxViolation as exc:
        return f"[错误] {exc}"
    except Exception as exc:
        return f"[错误] 写入文件失败: {exc}"


def _tool_list_directory(path: str = ".") -> str:
    """List the contents of *path* (defaults to the workspace root)."""
    try:
        safe = _resolve(path) if path else _resolve(".")
        entries = sorted(os.listdir(safe))
        lines = []
        for e in entries:
            full = os.path.join(safe, e)
            tag = "/" if os.path.isdir(full) else ""
            try:
                size = os.path.getsize(full)
            except OSError:
                size = 0
            lines.append(f"  {e}{tag}  ({_fmt_size(size)})")
        if not lines:
            return f"[空目录] {safe}"
        return f"{safe}  ({len(entries)} 项):\n" + "\n".join(lines)
    except SandboxViolation as exc:
        return f"[错误] {exc}"
    except Exception as exc:
        return f"[错误] 列目录失败: {exc}"


def _tool_search_code(pattern: str, path: str = ".") -> str:
    """Search for *pattern* in files under *path* (uses grep/ripgrep if available)."""
    import glob as _glob

    try:
        safe_dir = _resolve(path) if path else _resolve(".")
    except SandboxViolation as exc:
        return f"[错误] {exc}"
    try:
        # prefer rg (ripgrep) for speed
        result = subprocess.run(
            ["rg", "--no-heading", "-n", "--color=never", "-e", pattern, safe_dir],
            capture_output=True, text=True, timeout=15, cwd=safe_dir,
        )
        if result.returncode in (0, 1):
            out = result.stdout.strip()
            if not out:
                return f"[未找到] 在 {safe_dir} 中未匹配 '{pattern}'"
            lines = out.split("\n")[:80]
            if len(lines) >= 80:
                lines.append("... [结果过多，仅显示前80行]")
            return "\n".join(lines)
        return f"[错误] 搜索失败: {result.stderr.strip()}"
    except FileNotFoundError:
        # fallback to Python glob + str.find
        import fnmatch as _fnmatch

        hits: list[str] = []
        patterns = ["*.py", "*.md", "*.txt", "*.json", "*.toml", "*.yaml", "*.yml", "*.js", "*.ts", "*.html", "*.css", "*.bat"]
        for root, _dirs, files in os.walk(safe_dir):
            if ".git" in root or "__pycache__" in root or ".venv" in root or "node_modules" in root:
                continue
            for fn in files:
                if any(_fnmatch.fnmatch(fn, p) for p in patterns):
                    fp = os.path.join(root, fn)
                    try:
                        with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                            for lineno, line in enumerate(fh, 1):
                                if pattern.lower() in line.lower():
                                    rel = os.path.relpath(fp, safe_dir)
                                    hits.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                                    if len(hits) >= 80:
                                        break
                    except Exception:
                        continue
                if len(hits) >= 80:
                    break
            if len(hits) >= 80:
                break
        if not hits:
            return f"[未找到] 在 {safe_dir} 中未匹配 '{pattern}'"
        return "\n".join(hits)
    except Exception as exc:
        return f"[错误] 搜索失败: {exc}"


def _tool_run_command(command: str) -> str:
    """Execute a shell command and return stdout+stderr. Timeout: 60s.

    Runs in the active workspace root (sandbox) when set, else the process CWD.
    """
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            timeout=60, cwd=_command_cwd(), env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        out = result.stdout.strip()
        err = result.stderr.strip()
        parts = []
        if out:
            parts.append(out)
        if err:
            parts.append(f"[stderr]\n{err}")
        parts.append(f"[exit {result.returncode}]")
        return "\n".join(parts)
    except subprocess.TimeoutExpired:
        return "[错误] 命令超时(60秒)"
    except Exception as exc:
        return f"[错误] 命令执行失败: {exc}"


def _git_env() -> dict:
    """Return environment dict that forces git to output UTF-8."""
    return {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "LC_ALL": "C.UTF-8",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "i18n.logOutputEncoding",
        "GIT_CONFIG_VALUE_0": "UTF-8",
        "GIT_CONFIG_KEY_1": "core.quotepath",
        "GIT_CONFIG_VALUE_1": "false",
    }


def _tool_git_diff(path: str = ".") -> str:
    """Show git diff (unstaged + staged changes) in *path*."""
    import subprocess as _sp

    try:
        cwd = _resolve(path) if path else _command_cwd()
        # Verify cwd is inside a git repo (fail early with clear message)
        check = _sp.run(
            ["git", "-C", cwd, "rev-parse", "--git-dir"],
            capture_output=True, timeout=5, env=_git_env(),
        )
        if check.returncode != 0:
            return f"[错误] {cwd} 不是一个 git 仓库。"

        result = _sp.run(
            ["git", "-C", cwd, "diff", "--stat"],
            capture_output=True, timeout=15, env=_git_env(),
        )
        if result.returncode != 0:
            err = result.stderr.decode("utf-8", errors="replace").strip()
            return f"[错误] git diff 失败: {err}"
        stat = result.stdout.decode("utf-8", errors="replace").strip()
        if not stat:
            return "[干净] 工作区无未提交变更。"
        detail = _sp.run(
            ["git", "-C", cwd, "diff", "--unified=3"],
            capture_output=True, timeout=15, env=_git_env(),
        )
        diff_text = detail.stdout.decode("utf-8", errors="replace").strip()
        # Truncate safely on character boundary (already decoded str)
        if len(diff_text) > 6000:
            diff_text = diff_text[:6000] + "\n... [diff 已截断]"
        return f"{stat}\n\n--- 详细变更 ---\n{diff_text}"
    except FileNotFoundError:
        return "[错误] 未找到 git 命令。请确认 git 已安装并在 PATH 中。"
    except _sp.TimeoutExpired:
        return "[错误] git diff 超时(15秒)。仓库可能过大。"
    except Exception as exc:
        return f"[错误] git diff 失败: {exc}"


def _tool_git_log(count: int = 5) -> str:
    """Show the last *count* git commits (one-line format)."""
    import subprocess as _sp

    # Validate count
    try:
        count = int(count)
    except (TypeError, ValueError):
        return f"[错误] count 参数必须是整数，收到: {count!r}"
    count = max(1, min(count, 20))

    try:
        check = _sp.run(
            ["git", "rev-parse", "--git-dir"],
            capture_output=True, timeout=5, cwd=_command_cwd(), env=_git_env(),
        )
        if check.returncode != 0:
            return "[错误] 当前目录不是一个 git 仓库。"

        result = _sp.run(
            ["git", "log", f"-{count}", "--oneline", "--decorate"],
            capture_output=True, timeout=10,
            cwd=_command_cwd(), env=_git_env(),
        )
        if result.returncode != 0:
            err = result.stderr.decode("utf-8", errors="replace").strip()
            return f"[错误] git log 失败: {err}"
        return result.stdout.decode("utf-8", errors="replace").strip() or "(仓库无提交记录)"
    except FileNotFoundError:
        return "[错误] 未找到 git 命令。请确认 git 已安装并在 PATH 中。"
    except _sp.TimeoutExpired:
        return "[错误] git log 超时(10秒)。"
    except Exception as exc:
        return f"[错误] git log 失败: {exc}"


def _tool_assert_claim(
    statement: str,
    claim_level: str = "interpretation",
    high_risk: bool = False,
    raw_evidence_references: list | None = None,
    experiment_configs: list | None = None,
    result_hashes: list | None = None,
    statistical_summaries: dict | None = None,
    relevant_citations: list | None = None,
    known_limitations: list | None = None,
) -> str:
    """Declare a load-bearing conclusion so it can be independently verified.

    This tool performs no file/command side effect. It exists so the Executor can
    surface a structured, evidence-backed claim that the autonomous loop routes
    through the independent Verifier (B') before accepting it (防共同幻觉/claim 漂移).
    The autonomous session intercepts the call via the ``tool_call`` event; the
    return value just confirms receipt to the model.
    """
    return (
        f"[已登记承重结论] '{statement[:120]}' (level={claim_level}, "
        f"high_risk={bool(high_risk)})。该结论将由独立审查者复核后才被采纳。"
    )


def _tool_request_decision(
    decision_to_make: str,
    options: list | None = None,
    current_objective: str = "",
    completed: str = "",
    evidence_per_option: dict | None = None,
    cost_and_duration: str = "",
    reversibility: str = "",
    main_uncertainty: str = "",
    recommended_choice: str = "",
    if_postponed: str = "",
) -> str:
    """Raise a decision request at a fork (method/design choice) for review.

    Side-effect free. The autonomous session intercepts this call, packages a
    structured DecisionRequest, runs it past the cross-family Supervisor + the
    deterministic two-layer triage, and feeds the verdict back as this tool's
    result. When no session is wired (e.g. the local Vibe panel) the fallback
    below simply acknowledges receipt.
    """
    return (
        f"[已登记决策请求] '{decision_to_make[:120]}'。"
        "（未接入决策后端时为占位回执；在自治会话中将由跨模型族审查者评议 + 确定性裁决后返回结论。）"
    )


def _tool_propose_plan(stages: list | None = None) -> str:
    """Propose a research-stage plan for the project (开场生成阶段计划).

    Side-effect free. The autonomous session intercepts this call, records the
    plan to the event stream and drives the project stage-by-stage. Without a
    session (local Vibe) this is just an acknowledgement.
    """
    n = len(stages) if isinstance(stages, (list, tuple)) else 0
    return f"[已登记研究计划] 共 {n} 个阶段。项目将按此计划逐阶段推进（你可随时调整）。"


def _tool_complete_stage(stage_id: str = "", summary: str = "") -> str:
    """Declare the current research stage complete (请求进入下一阶段).

    Side-effect free. The autonomous session intercepts this call, runs the
    completion past independent review (复核把关) before advancing; the verdict is
    returned here. Without a session this is just an acknowledgement.
    """
    return f"[已请求完成阶段] '{stage_id or '当前阶段'}'。将经复核把关后再进入下一阶段。"


def _tool_search_literature(query: str, max_results: int = 5) -> str:
    """Search arXiv for real papers on a topic (so citations point at real work).

    Returns a citation-ready text block. Network/parse failures degrade to a
    clear message instead of raising, so the tool loop never crashes on them.
    """
    from dual_ai_orchestrator.providers.arxiv import (
        ArxivError,
        format_results,
        search_arxiv,
    )

    q = (query or "").strip()
    if not q:
        return "[错误] search_literature 需要 query 参数（检索关键词）。"
    try:
        n = int(max_results) if max_results else 5
    except (TypeError, ValueError):
        n = 5
    try:
        papers = search_arxiv(q, max_results=n)
    except ArxivError as exc:
        return f"[文献检索失败] {exc}（可稍后重试；不要因此编造引用）。"
    if not papers:
        return f"[未找到] arXiv 上没有与 '{q}' 匹配的论文。请勿编造引用。"
    header = f"在 arXiv 找到 {len(papers)} 篇与 '{q}' 相关的真实论文：\n\n"
    return header + format_results(papers)


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n}{unit}"
        n //= 1024
    return f"{n}GB"


# ═══════════════════════════════════════════════════════════════════════════
# Public registry
# ═══════════════════════════════════════════════════════════════════════════

TOOLS: list[Tool] = [
    Tool(
        name="read_file",
        description="读取指定文件的内容。用于查看代码、配置、文档等文件。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "要读取的文件路径（相对或绝对）"},
            },
            "required": ["path"],
        },
        fn=_tool_read_file,
        is_readonly=True,
    ),
    Tool(
        name="write_file",
        description="将内容写入文件。会创建不存在的父目录。用于创建或修改代码文件、配置文件等。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "目标文件路径"},
                "content": {"type": "string", "description": "要写入的完整文件内容"},
            },
            "required": ["path", "content"],
        },
        fn=_tool_write_file,
        is_readonly=False,
    ),
    Tool(
        name="list_directory",
        description="列出目录中的文件和子目录。用于了解项目结构。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "目录路径（默认当前目录）"},
            },
            "required": [],
        },
        fn=_tool_list_directory,
        is_readonly=True,
    ),
    Tool(
        name="search_code",
        description="在代码库中搜索指定文本或正则表达式。用于查找函数定义、引用、配置项等。",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "搜索关键词或正则表达式"},
                "path": {"type": "string", "description": "搜索根目录（默认当前目录）"},
            },
            "required": ["pattern"],
        },
        fn=_tool_search_code,
        is_readonly=True,
    ),
    Tool(
        name="run_command",
        description="执行一条 shell 命令并返回输出。用于运行测试、安装依赖、编译等。超时60秒。",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "要执行的命令"},
            },
            "required": ["command"],
        },
        fn=_tool_run_command,
        is_readonly=False,
        is_destructive=True,
    ),
    Tool(
        name="git_diff",
        description="查看当前工作区的 git 变更（未提交的修改）。用于了解自己改了什么、审查改动。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "仓库路径（默认当前目录）"},
            },
            "required": [],
        },
        fn=_tool_git_diff,
        is_readonly=True,
    ),
    Tool(
        name="git_log",
        description="查看最近的 git 提交记录。用于了解项目历史、查找之前的改动。",
        parameters={
            "type": "object",
            "properties": {
                "count": {"type": "integer", "description": "显示的提交数量（默认5，最大20）"},
            },
            "required": [],
        },
        fn=_tool_git_log,
        is_readonly=True,
    ),
    Tool(
        name="assert_claim",
        description=(
            "当你得出一个【承重结论】（会写进论文/报告、影响方向判断的关键论断）时调用此工具，"
            "把结论和支撑证据登记下来，交给独立审查者复核后再采纳。普通工作步骤不需要调用；"
            "只在你要主张'方法X优于基线/达到SOTA/某机制成立'这类需要被证据支撑的结论时调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "statement": {"type": "string", "description": "承重结论的完整陈述"},
                "claim_level": {
                    "type": "string",
                    "enum": ["observation", "interpretation", "mechanism_hypothesis", "proven_conclusion"],
                    "description": "结论强度等级（观察/解释/机制假设/已证结论）",
                },
                "high_risk": {"type": "boolean", "description": "是否高风险结论（涉及核心主张/可能被夸大）"},
                "raw_evidence_references": {"type": "array", "items": {"type": "string"}, "description": "原始证据引用（文件/结果路径）"},
                "experiment_configs": {"type": "array", "items": {"type": "string"}, "description": "实验配置引用"},
                "result_hashes": {"type": "array", "items": {"type": "string"}, "description": "结果哈希/标识"},
                "statistical_summaries": {"type": "object", "description": "统计摘要（指标名→数值）"},
                "relevant_citations": {"type": "array", "items": {"type": "string"}, "description": "相关文献引用"},
                "known_limitations": {"type": "array", "items": {"type": "string"}, "description": "已知局限"},
            },
            "required": ["statement"],
        },
        fn=_tool_assert_claim,
        is_readonly=True,
    ),
    Tool(
        name="request_decision",
        description=(
            "当你走到一个【方向性/方法设计岔路口】、需要在多个方案中做选择，且这个选择会显著影响后续工作"
            "（如：用对比学习还是知识蒸馏？消融实验怎么设计？是否换数据集？现在就成文还是再补实验？）时调用。"
            "把决策点、候选方案及各自证据、代价/可逆性/主要不确定性、你的推荐都填上。审查者会跨模型族评议、"
            "确定性控制平面会裁决：低风险自动定夺并把结论返回给你继续干；高风险/不可逆会升级给人。"
            "普通的、显而易见的步骤不要调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "decision_to_make": {"type": "string", "description": "需要决策的具体问题"},
                "options": {
                    "type": "array",
                    "description": "候选方案列表，每项 {option_id, description}",
                    "items": {
                        "type": "object",
                        "properties": {
                            "option_id": {"type": "string"},
                            "description": {"type": "string"},
                        },
                    },
                },
                "current_objective": {"type": "string", "description": "当前阶段目标"},
                "completed": {"type": "string", "description": "已完成的相关工作"},
                "evidence_per_option": {"type": "object", "description": "各方案的支撑证据（option_id→证据）"},
                "cost_and_duration": {"type": "string", "description": "各方案的代价与耗时"},
                "reversibility": {"type": "string", "description": "决策的可逆性（能否回退）"},
                "main_uncertainty": {"type": "string", "description": "主要不确定性"},
                "recommended_choice": {"type": "string", "description": "你推荐的方案及理由"},
                "if_postponed": {"type": "string", "description": "若搁置/不决策的后果"},
            },
            "required": ["decision_to_make"],
        },
        fn=_tool_request_decision,
        is_readonly=True,
    ),
    Tool(
        name="propose_plan",
        description=(
            "【项目开始时】调用一次：为这篇论文/研究提出从 0 到 100 的阶段计划。"
            "根据用户的选题给出有序的研究阶段（如 文献综述→方法设计→实验设计→运行实验→结果分析→成文→修订）。"
            "需要用户亲自运行实验的阶段，把 needs_human 设为 true。若项目已有计划则不要再调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "stages": {
                    "type": "array",
                    "description": "有序的研究阶段列表",
                    "items": {
                        "type": "object",
                        "properties": {
                            "stage_id": {"type": "string", "description": "阶段英文短标识（唯一）"},
                            "title": {"type": "string", "description": "阶段中文名称"},
                            "goal": {"type": "string", "description": "该阶段要达成的目标/产出"},
                            "needs_human": {"type": "boolean", "description": "是否需要用户亲自完成（如跑实验）"},
                        },
                        "required": ["stage_id", "title", "goal"],
                    },
                },
            },
            "required": ["stages"],
        },
        fn=_tool_propose_plan,
        is_readonly=True,
    ),
    Tool(
        name="complete_stage",
        description=(
            "当你判断【当前研究阶段】已经完成、可以进入下一阶段时调用。"
            "系统会经独立复核把关后才真正进阶。填上 stage_id 和该阶段的成果总结。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "stage_id": {"type": "string", "description": "当前阶段的标识"},
                "summary": {"type": "string", "description": "该阶段完成情况与主要成果总结"},
            },
            "required": ["stage_id"],
        },
        fn=_tool_complete_stage,
        is_readonly=True,
    ),
    Tool(
        name="search_literature",
        description=(
            "在 arXiv 上检索【真实存在】的相关论文（用于文献综述、找相关工作、为论断找真实引用）。"
            "做文献相关的 assert_claim 或写综述时，先用它查到真实论文再引用，不要凭记忆编造引用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词（英文效果更好，如 'cross-domain action recognition'）"},
                "max_results": {"type": "integer", "description": "返回论文数（默认5，最大20）"},
            },
            "required": ["query"],
        },
        fn=_tool_search_literature,
        is_readonly=True,
    ),
]

_TOOL_BY_NAME: dict[str, Tool] = {t.name: t for t in TOOLS}

# OpenAI function-calling format
OPENAI_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
        },
    }
    for t in TOOLS
]


def get_tool(name: str) -> Tool | None:
    return _TOOL_BY_NAME.get(name)


def execute_tool(name: str, arguments: dict) -> str:
    """Execute a named tool with the given arguments. Returns result string."""
    tool = _TOOL_BY_NAME.get(name)
    if tool is None:
        return f"[错误] 未知工具: {name}"
    try:
        return tool.fn(**arguments)
    except TypeError as exc:
        return f"[错误] 工具参数不匹配 ({name}): {exc}"
    except Exception as exc:
        return f"[错误] 工具执行异常 ({name}): {exc}"
