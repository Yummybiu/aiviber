"""Paper assembly — stitch workspace Markdown sections into one coherent draft.

The Executor writes paper sections as .md files (no fixed naming); these tests
cover the canonical section ordering, the assembled document shape, exclusion of
inputs//.aiviber/ and prior exports, and the honest empty case.
"""

from __future__ import annotations

import os
import tempfile

from dual_ai_orchestrator.app.paper_export import (
    assemble_paper,
    collect_markdown,
    export_paper,
    order_sections,
)


# --- ordering ---------------------------------------------------------------
def test_canonical_section_order():
    secs = [
        ("06_conclusion.md", ""), ("results.md", ""), ("01_intro.md", ""),
        ("related_work.md", ""), ("method.md", ""), ("abstract.md", ""),
        ("experiments.md", ""), ("references.md", ""),
    ]
    names = [n for n, _ in order_sections(secs)]
    assert names.index("abstract.md") < names.index("01_intro.md")
    assert names.index("01_intro.md") < names.index("related_work.md")
    assert names.index("related_work.md") < names.index("method.md")
    assert names.index("method.md") < names.index("experiments.md")
    assert names.index("experiments.md") < names.index("results.md")
    assert names.index("results.md") < names.index("06_conclusion.md")
    assert names[-1] == "references.md"


def test_ordering_is_deterministic():
    secs = [("b_method.md", ""), ("a_method.md", "")]
    assert order_sections(secs) == order_sections(list(reversed(secs)))


def test_chinese_keywords_recognised():
    secs = [("结论.md", ""), ("摘要.md", ""), ("方法.md", "")]
    names = [n for n, _ in order_sections(secs)]
    assert names == ["摘要.md", "方法.md", "结论.md"]


# --- assembly ---------------------------------------------------------------
def test_assemble_includes_toc_and_sections_and_source_note():
    md = assemble_paper("proj", [("intro.md", "这是引言。"), ("method.md", "这是方法。")])
    assert "# proj — 论文初稿" in md
    assert "## 目录" in md
    assert "自动拼装" in md  # honest machine-assembled note
    assert "这是引言。" in md and "这是方法。" in md
    assert "<!-- 来源文件: intro.md -->" in md
    # intro before method per canonical order
    assert md.index("intro") < md.index("method")


def test_assemble_empty_is_honest():
    md = assemble_paper("proj", [])
    assert "还没有 Markdown 章节文件" in md


# --- collection -------------------------------------------------------------
def test_collect_excludes_inputs_aiviber_and_prior_export():
    with tempfile.TemporaryDirectory() as ws:
        # real section files
        for fn, body in [("intro.md", "I"), ("method.md", "M")]:
            with open(os.path.join(ws, fn), "w", encoding="utf-8") as fh:
                fh.write(body)
        # excluded: inputs/ , .aiviber/ , a prior export, a non-md file
        os.makedirs(os.path.join(ws, "inputs"))
        with open(os.path.join(ws, "inputs", "notes.md"), "w", encoding="utf-8") as fh:
            fh.write("X")
        os.makedirs(os.path.join(ws, ".aiviber"))
        with open(os.path.join(ws, ".aiviber", "x.md"), "w", encoding="utf-8") as fh:
            fh.write("X")
        with open(os.path.join(ws, "PAPER_DRAFT.md"), "w", encoding="utf-8") as fh:
            fh.write("old export")
        with open(os.path.join(ws, "data.txt"), "w", encoding="utf-8") as fh:
            fh.write("not md")

        collected = {n for n, _ in collect_markdown(ws)}
        assert collected == {"intro.md", "method.md"}


def test_export_paper_end_to_end():
    with tempfile.TemporaryDirectory() as ws:
        with open(os.path.join(ws, "abstract.md"), "w", encoding="utf-8") as fh:
            fh.write("摘要内容")
        with open(os.path.join(ws, "method.md"), "w", encoding="utf-8") as fh:
            fh.write("方法内容")
        md = export_paper("my_paper", ws)
        assert "摘要内容" in md and "方法内容" in md
        assert md.index("摘要内容") < md.index("方法内容")


def test_collect_absent_dir():
    assert collect_markdown(os.path.join(tempfile.gettempdir(), "nope_xyz_123")) == []
