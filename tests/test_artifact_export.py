"""Unit tests for Artifact export + format validation (spec task 21.3).

Covers Requirement 23 export semantics on top of the reused versioned
``ArtifactRepository`` (task 21.1):

* R23.3 - a supported format exports the Artifact's *current* (highest) version,
  deterministically and well within the 10-second budget;
* R23.4 - exporting a non-existent Artifact is rejected and produces no product;
* R23.5 - an unsupported format is rejected and produces no product.
"""

from __future__ import annotations

import json
import sqlite3
import time

import pytest

from dual_ai_orchestrator.persistence import (
    SUPPORTED_EXPORT_FORMATS,
    ArtifactExporter,
    ArtifactNotFoundError,
    ArtifactRepository,
    ExportResult,
    UnsupportedExportFormatError,
    init_db,
)


@pytest.fixture
def conn(tmp_path) -> sqlite3.Connection:
    c = init_db(tmp_path / "orchestrator.db")
    try:
        yield c
    finally:
        c.close()


@pytest.fixture
def repo(conn: sqlite3.Connection) -> ArtifactRepository:
    return ArtifactRepository(conn)


@pytest.fixture
def exporter(repo: ArtifactRepository) -> ArtifactExporter:
    return ArtifactExporter(repo)


# --- R23.3 export the current version in a supported format ------------------
def test_export_text_returns_current_version_content(repo, exporter) -> None:
    repo.save("draft", "v1 body")
    repo.save("draft", "v2 body")  # current version

    result = exporter.export("draft", "text")

    assert isinstance(result, ExportResult)
    assert result.version == 2  # current (highest) version, not v1
    assert result.content == "v2 body"
    assert result.format == "text"
    assert result.media_type == "text/plain"
    assert result.filename == "draft.txt"


def test_export_markdown_includes_content(repo, exporter) -> None:
    repo.save("paper", "## Section\n\nbody text")
    result = exporter.export("paper", "markdown")
    assert result.format == "markdown"
    assert result.media_type == "text/markdown"
    assert result.filename == "paper.md"
    assert "body text" in result.content  # content preserved


def test_export_json_is_deterministic_and_round_trips(repo, exporter) -> None:
    repo.save("data", "hello", cycle_seq=3)
    result = exporter.export("data", "json")
    assert result.format == "json"
    assert result.media_type == "application/json"

    payload = json.loads(result.content)
    assert payload["artifact_id"] == "data"
    assert payload["version"] == 1
    assert payload["cycle_seq"] == 3
    assert payload["content"] == "hello"

    # Determinism: exporting again yields byte-identical content.
    again = exporter.export("data", "json")
    assert again.content == result.content


def test_export_html_escapes_content(repo, exporter) -> None:
    repo.save("page", "<script>alert(1)</script>")
    result = exporter.export("page", "html")
    assert result.format == "html"
    assert result.media_type == "text/html"
    assert "<script>" not in result.content  # escaped
    assert "&lt;script&gt;" in result.content


def test_export_accepts_aliases_and_is_case_insensitive(repo, exporter) -> None:
    repo.save("draft", "body")
    assert exporter.export("draft", "MD").format == "markdown"
    assert exporter.export("draft", "  Txt ").format == "text"
    assert exporter.export("draft", "JSON").format == "json"


def test_export_current_version_after_many_updates(repo, exporter) -> None:
    for i in range(60):  # exercises retention/pruning in the repository
        repo.save("draft", f"content-{i}")
    result = exporter.export("draft", "text")
    assert result.version == 60
    assert result.content == "content-59"


def test_export_completes_well_within_budget(repo, exporter) -> None:
    # R23.3: deterministic in-memory export is far under the 10s budget.
    repo.save("draft", "x" * 100_000)
    start = time.monotonic()
    exporter.export("draft", "json")
    assert time.monotonic() - start < 10.0


# --- R23.4 reject export of a non-existent Artifact, produce no product -------
def test_export_missing_artifact_rejected(exporter) -> None:
    with pytest.raises(ArtifactNotFoundError) as exc:
        exporter.export("ghost", "text")
    assert "ghost" in str(exc.value)  # error names the missing artifact


def test_export_missing_artifact_produces_no_product(repo, exporter) -> None:
    # A different artifact exists, but the requested one does not.
    repo.save("exists", "body")
    with pytest.raises(ArtifactNotFoundError):
        exporter.export("ghost", "text")
    # No version was created for the missing artifact as a side effect.
    assert repo.latest_version("ghost") is None


# --- R23.5 reject unsupported format, produce no product ---------------------
def test_export_unsupported_format_rejected(repo, exporter) -> None:
    repo.save("draft", "body")
    with pytest.raises(UnsupportedExportFormatError) as exc:
        exporter.export("draft", "pdf")
    msg = str(exc.value)
    assert "pdf" in msg
    # Error names the supported set.
    for fmt in SUPPORTED_EXPORT_FORMATS:
        assert fmt in msg


def test_unsupported_format_checked_before_storage(exporter) -> None:
    # Even when the artifact does not exist, an unsupported format is rejected
    # as UnsupportedExportFormatError (format validated first, no product).
    with pytest.raises(UnsupportedExportFormatError):
        exporter.export("ghost", "docx")


def test_is_supported_and_supported_formats() -> None:
    assert ArtifactExporter.supported_formats() == SUPPORTED_EXPORT_FORMATS
    assert ArtifactExporter.is_supported("markdown")
    assert ArtifactExporter.is_supported("MD")  # alias + case
    assert not ArtifactExporter.is_supported("pdf")
    assert not ArtifactExporter.is_supported("")


def test_empty_format_rejected(repo, exporter) -> None:
    repo.save("draft", "body")
    with pytest.raises(UnsupportedExportFormatError):
        exporter.export("draft", "")
