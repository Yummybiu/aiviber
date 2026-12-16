"""arXiv literature search (public API, no key) for evidence-grounded citations.

The autonomous Executor can fabricate bibliographic references (the evidence-file
check only guards *result files*, not citations). This module lets it search the
real arXiv API so a literature claim points at a paper that actually exists.

Two pieces, mirroring the project's provider style:

* :func:`parse_arxiv_atom` — a **pure, deterministic** parser turning an arXiv
  Atom XML response into a list of paper dicts. No network, fully unit-testable.
* :func:`search_arxiv` — performs the HTTP query (stdlib only) and parses it.

arXiv API: ``http://export.arxiv.org/api/query?search_query=...&max_results=N``
(see https://info.arxiv.org/help/api/user-manual.html). Best-effort and
fault-tolerant: network/parse failures raise :class:`ArxivError` so callers can
surface a clear message rather than crash the loop.
"""

from __future__ import annotations

import urllib.parse
import urllib.request
from xml.etree import ElementTree as ET

__all__ = ["ArxivError", "ArxivPaper", "parse_arxiv_atom", "search_arxiv", "format_results"]

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV_ENDPOINT = "http://export.arxiv.org/api/query"


class ArxivError(Exception):
    """Raised on transport / parse failure of an arXiv query."""


class ArxivPaper(dict):
    """A parsed arXiv paper (a plain dict with known keys).

    Keys: ``arxiv_id``, ``title``, ``authors`` (list[str]), ``summary``,
    ``published`` (YYYY-MM-DD), ``pdf_url``, ``abs_url``, ``primary_category``.
    """


def _text(node) -> str:
    return (node.text or "").strip() if node is not None else ""


def _normalise_ws(s: str) -> str:
    return " ".join(s.split())


def parse_arxiv_atom(xml: str | bytes) -> list[ArxivPaper]:
    """Parse an arXiv Atom XML response into a list of :class:`ArxivPaper`.

    Pure and deterministic — no network. Robust to missing fields (they default
    to empty / empty-list). Raises :class:`ArxivError` only when the XML itself
    cannot be parsed.
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ArxivError(f"无法解析 arXiv 响应: {exc}") from exc

    papers: list[ArxivPaper] = []
    for entry in root.findall(f"{_ATOM}entry"):
        raw_id = _text(entry.find(f"{_ATOM}id"))
        # id looks like http://arxiv.org/abs/2401.01234v1 → keep the tail
        arxiv_id = raw_id.rsplit("/", 1)[-1] if raw_id else ""

        title = _normalise_ws(_text(entry.find(f"{_ATOM}title")))
        summary = _normalise_ws(_text(entry.find(f"{_ATOM}summary")))
        published = _text(entry.find(f"{_ATOM}published"))[:10]  # YYYY-MM-DD

        authors = [
            _normalise_ws(_text(a.find(f"{_ATOM}name")))
            for a in entry.findall(f"{_ATOM}author")
        ]
        authors = [a for a in authors if a]

        pdf_url = ""
        abs_url = raw_id
        for link in entry.findall(f"{_ATOM}link"):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                pdf_url = link.get("href", "") or pdf_url
            if link.get("rel") == "alternate":
                abs_url = link.get("href", "") or abs_url

        primary = entry.find("{http://arxiv.org/schemas/atom}primary_category")
        primary_category = primary.get("term", "") if primary is not None else ""

        if not (title or arxiv_id):
            continue
        papers.append(ArxivPaper(
            arxiv_id=arxiv_id,
            title=title,
            authors=authors,
            summary=summary,
            published=published,
            pdf_url=pdf_url,
            abs_url=abs_url,
            primary_category=primary_category,
        ))
    return papers


def search_arxiv(query: str, *, max_results: int = 5, timeout: float = 20.0) -> list[ArxivPaper]:
    """Query the public arXiv API and return parsed papers (network).

    Raises :class:`ArxivError` on transport failure. ``max_results`` is clamped to
    a sane 1..20 to keep responses small and the loop fast.
    """
    q = (query or "").strip()
    if not q:
        return []
    n = max(1, min(int(max_results or 5), 20))
    params = urllib.parse.urlencode({
        "search_query": f"all:{q}",
        "start": 0,
        "max_results": n,
        "sortBy": "relevance",
        "sortOrder": "descending",
    })
    url = f"{_ARXIV_ENDPOINT}?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AiViber/1.0 (research assistant)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except Exception as exc:  # urllib raises a variety of errors
        raise ArxivError(f"arXiv 查询失败: {exc}") from exc
    return parse_arxiv_atom(raw)


def format_results(papers: list[ArxivPaper]) -> str:
    """Render papers as a compact, citation-ready text block for the Executor."""
    if not papers:
        return "[未找到相关论文]"
    lines: list[str] = []
    for i, p in enumerate(papers, 1):
        authors = ", ".join(p.get("authors", [])[:3])
        if len(p.get("authors", [])) > 3:
            authors += " et al."
        year = (p.get("published") or "")[:4]
        lines.append(
            f"{i}. {p.get('title', '(无标题)')}\n"
            f"   作者: {authors or '未知'} ({year or '?'})  ·  arXiv:{p.get('arxiv_id', '?')}\n"
            f"   链接: {p.get('abs_url', '')}\n"
            f"   摘要: {(p.get('summary', '') or '')[:280]}"
        )
    return "\n\n".join(lines)
