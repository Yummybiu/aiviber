"""arXiv literature-search parsing + tool behaviour (no real network).

The Executor can now search arXiv for *real* papers so a literature citation
points at work that actually exists (the evidence-file check only guards result
files, not citations). These tests cover the pure Atom parser against a fixture
and the search_literature tool's graceful degradation, without hitting the
network (search_arxiv is monkeypatched).
"""

from __future__ import annotations

import dual_ai_orchestrator.providers.arxiv as arxiv
from dual_ai_orchestrator.cognitive_plane.tools import execute_tool
from dual_ai_orchestrator.providers.arxiv import (
    ArxivError,
    format_results,
    parse_arxiv_atom,
)

_FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.01234v1</id>
    <published>2024-01-03T18:00:00Z</published>
    <title>Cross-Domain Action Recognition via Semantic Prototypes</title>
    <summary>  We propose a method that aligns semantic prototypes
    across domains.   </summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Smith</name></author>
    <link href="http://arxiv.org/abs/2401.01234v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.01234v1" rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.CV"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2402.05678v2</id>
    <published>2024-02-09T10:00:00Z</published>
    <title>A Second Paper</title>
    <summary>Another abstract.</summary>
    <author><name>Alice</name></author>
  </entry>
</feed>"""


# --- pure parser ------------------------------------------------------------
def test_parse_extracts_core_fields():
    papers = parse_arxiv_atom(_FIXTURE)
    assert len(papers) == 2
    p = papers[0]
    assert p["arxiv_id"] == "2401.01234v1"
    assert "Cross-Domain Action Recognition" in p["title"]
    assert p["authors"] == ["Jane Doe", "John Smith"]
    assert p["published"] == "2024-01-03"
    assert p["pdf_url"] == "http://arxiv.org/pdf/2401.01234v1"
    assert p["primary_category"] == "cs.CV"
    # whitespace in the summary is normalised
    assert "  " not in p["summary"]


def test_parse_tolerates_missing_optional_fields():
    papers = parse_arxiv_atom(_FIXTURE)
    p2 = papers[1]
    assert p2["arxiv_id"] == "2402.05678v2"
    assert p2["pdf_url"] == ""  # no pdf link present
    assert p2["primary_category"] == ""


def test_parse_raises_on_bad_xml():
    import pytest

    with pytest.raises(ArxivError):
        parse_arxiv_atom("<not valid xml")


def test_format_results_is_citation_ready():
    out = format_results(parse_arxiv_atom(_FIXTURE))
    assert "arXiv:2401.01234v1" in out
    assert "Jane Doe" in out
    assert "2024" in out


def test_format_results_empty():
    assert "未找到" in format_results([])


# --- tool behaviour (network monkeypatched) ---------------------------------
def test_search_literature_tool_formats_results(monkeypatch):
    monkeypatch.setattr(arxiv, "search_arxiv", lambda q, **k: parse_arxiv_atom(_FIXTURE))
    out = execute_tool("search_literature", {"query": "cross-domain action recognition"})
    assert "找到 2 篇" in out
    assert "2401.01234v1" in out


def test_search_literature_tool_degrades_on_network_error(monkeypatch):
    def _boom(q, **k):
        raise ArxivError("连接超时")
    monkeypatch.setattr(arxiv, "search_arxiv", _boom)
    out = execute_tool("search_literature", {"query": "x"})
    assert "文献检索失败" in out
    assert "编造" in out  # explicitly tells the model not to fabricate


def test_search_literature_tool_handles_no_results(monkeypatch):
    monkeypatch.setattr(arxiv, "search_arxiv", lambda q, **k: [])
    out = execute_tool("search_literature", {"query": "zzz"})
    assert "未找到" in out


def test_search_literature_tool_requires_query():
    out = execute_tool("search_literature", {"query": "  "})
    assert "需要 query" in out
