"""Paper assembly — stitch the workspace's Markdown artifacts into one draft.

The autonomous Executor writes paper sections as ``.md`` files in the project
workspace (no fixed filename scheme). This module collects those files and
assembles them, in a sensible section order, into a single coherent Markdown
draft the user can download — the last mile of "0→100 产出论文".

Split for testability:
* :func:`order_sections` — pure ordering of (name, content) pairs by a section
  keyword heuristic then filename, fully unit-testable.
* :func:`assemble_paper` — pure assembly of an ordered section list into one
  Markdown document with a generated title + table of contents.
* :func:`collect_markdown` — scan a workspace dir for ``.md`` files (excludes
  ``inputs/`` and ``.aiviber/``); the only impure piece.
"""

from __future__ import annotations

import os

__all__ = ["order_sections", "assemble_paper", "collect_markdown", "export_paper"]

#: Section keyword → sort rank. Lower sorts earlier. Matched against the lower-cased
#: filename; a file matching none falls between the front-matter and the back-matter.
_SECTION_ORDER: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("title", "abstract", "摘要", "标题")),
    (1, ("intro", "introduction", "引言", "绪论")),
    (2, ("related", "background", "literature", "survey", "相关工作", "综述", "文献")),
    (3, ("method", "approach", "model", "方法", "模型")),
    (4, ("experiment", "setup", "实验", "设置")),
    (5, ("result", "analysis", "结果", "分析")),
    (6, ("discussion", "讨论")),
    (7, ("conclusion", "conclude", "结论", "总结")),
    (8, ("reference", "bibliography", "参考", "引用")),
)
_DEFAULT_RANK = 5  # unmatched sections sit with results-ish content


def _rank(name: str) -> int:
    low = name.lower()
    for rank, kws in _SECTION_ORDER:
        if any(k in low for k in kws):
            return rank
    return _DEFAULT_RANK


def order_sections(sections: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Order ``(name, content)`` pairs by section heuristic, then filename.

    Stable and deterministic: same input → same order. Front-matter (title/
    abstract) first, back-matter (references) last, the rest by canonical paper
    structure; ties broken by filename so runs are reproducible.
    """
    return sorted(sections, key=lambda nc: (_rank(nc[0]), nc[0].lower()))


def _section_heading(name: str) -> str:
    base = os.path.splitext(os.path.basename(name))[0]
    return base.replace("_", " ").replace("-", " ").strip() or name


def assemble_paper(project_id: str, sections: list[tuple[str, str]]) -> str:
    """Assemble ordered sections into one Markdown draft with a TOC.

    Pure. Each section becomes a level-2 heading derived from its filename,
    followed by its content. A note records that this is a machine-assembled
    draft (so a reader never mistakes it for a finished, human-edited paper).
    """
    ordered = order_sections(sections)
    lines: list[str] = [f"# {project_id} — 论文初稿（自动拼装）", ""]
    if not ordered:
        lines.append("_工作区中还没有 Markdown 章节文件可供拼装。_\n")
        return "\n".join(lines)

    lines.append("> 本文由 AiViber 从工作区的各章节 Markdown 文件按结构顺序自动拼装，"
                 "供整体审阅；请人工核对衔接、去重与引用后再定稿。\n")
    lines.append("## 目录\n")
    for name, _ in ordered:
        h = _section_heading(name)
        anchor = h.replace(" ", "-")
        lines.append(f"- [{h}](#{anchor})")
    lines.append("")
    for name, content in ordered:
        lines.append(f"## {_section_heading(name)}")
        lines.append(f"<!-- 来源文件: {name} -->")
        lines.append("")
        lines.append((content or "").strip())
        lines.append("")
    return "\n".join(lines) + "\n"


def collect_markdown(workspace_dir: str) -> list[tuple[str, str]]:
    """Collect ``.md`` files under ``workspace_dir`` as ``(rel_name, content)``.

    Excludes the ``inputs/`` (user results) and ``.aiviber/`` (db) subtrees and
    any generated paper file. Best-effort; unreadable files are skipped.
    """
    if not workspace_dir or not os.path.isdir(workspace_dir):
        return []
    out: list[tuple[str, str]] = []
    for dirpath, dirs, files in os.walk(workspace_dir):
        dirs[:] = [d for d in dirs if d not in ("inputs", ".aiviber", ".git", "__pycache__")]
        for fn in sorted(files):
            if not fn.lower().endswith(".md"):
                continue
            if fn == "PAPER_DRAFT.md":  # don't fold a prior export back in
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, workspace_dir).replace(os.sep, "/")
            try:
                with open(full, "r", encoding="utf-8", errors="replace") as fh:
                    out.append((rel, fh.read()))
            except OSError:
                continue
    return out


def export_paper(project_id: str, workspace_dir: str) -> str:
    """Collect + assemble the workspace's Markdown into one draft (convenience)."""
    return assemble_paper(project_id, collect_markdown(workspace_dir))
