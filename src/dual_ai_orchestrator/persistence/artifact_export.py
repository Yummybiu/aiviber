"""Artifact export with format validation (spec task 21.3).

Implements the export half of Requirement 23 on top of the versioned
:class:`~dual_ai_orchestrator.persistence.artifact_repository.ArtifactRepository`
delivered by task 21.1. Versioning / retention / round-trip retrieval is
**reused** from that repository and is intentionally not re-implemented here.

Guarantees (Requirement 23 / design.md "异常处理表" + Property 20):

* **R23.3 - export the current version in a supported format.** When the
  requested format belongs to :data:`SUPPORTED_EXPORT_FORMATS`, the exporter
  renders the Artifact's *current* (highest) version - obtained via
  :meth:`ArtifactRepository.get_latest` - into that format. The rendering is
  fully deterministic and in-memory (no AI, no network), so it completes well
  within the 10-second budget.
* **R23.4 - reject export of a non-existent Artifact.** If the Artifact has no
  persisted version, the request is rejected with :class:`ArtifactNotFoundError`
  (the message names the missing ``artifact_id``) and **no export product is
  produced** (the function raises instead of returning an :class:`ExportResult`).
* **R23.5 - reject an unsupported format.** If the requested format is not in
  :data:`SUPPORTED_EXPORT_FORMATS`, the request is rejected with
  :class:`UnsupportedExportFormatError` (the message names the bad format and
  the supported set) and **no export product is produced**.

Validation order is *format first, then existence*: an unsupported format is
rejected without touching storage. Either rejection path produces no product,
satisfying R23.4 / R23.5 regardless of order.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass

from dual_ai_orchestrator.common.models import Artifact
from dual_ai_orchestrator.persistence.artifact_repository import ArtifactRepository

# Canonical, predefined set of supported export formats (R23.5 "受支持的导出
# 格式集合"). Membership in this frozenset is the deterministic accept/reject
# gate; anything outside it is rejected with no product.
SUPPORTED_EXPORT_FORMATS: frozenset[str] = frozenset({"markdown", "json", "text", "html"})

# Convenience aliases that normalize onto a canonical format. Case is folded
# before lookup, so e.g. "MD", "md", "Markdown" all map to "markdown".
_FORMAT_ALIASES: dict[str, str] = {
    "md": "markdown",
    "markdown": "markdown",
    "json": "json",
    "txt": "text",
    "text": "text",
    "plain": "text",
    "html": "html",
    "htm": "html",
}

# Per-format media type + filename extension metadata.
_FORMAT_MEDIA_TYPE: dict[str, str] = {
    "markdown": "text/markdown",
    "json": "application/json",
    "text": "text/plain",
    "html": "text/html",
}
_FORMAT_EXTENSION: dict[str, str] = {
    "markdown": "md",
    "json": "json",
    "text": "txt",
    "html": "html",
}


class ArtifactExportError(RuntimeError):
    """Base class for export failures (no product is generated when raised)."""


class ArtifactNotFoundError(ArtifactExportError):
    """Raised when exporting an Artifact that has no persisted version (R23.4).

    Signals the request was rejected and no export product was produced; the
    message names the missing ``artifact_id``.
    """


class UnsupportedExportFormatError(ArtifactExportError):
    """Raised when the requested export format is unsupported (R23.5).

    Signals the request was rejected and no export product was produced; the
    message names the offending format and the supported set.
    """


@dataclass(frozen=True)
class ExportResult:
    """A successfully produced export product for an Artifact's current version.

    Immutable by construction so callers cannot mutate a produced product.
    """

    artifact_id: str
    version: int
    format: str
    media_type: str
    filename: str
    content: str


def _normalize_format(export_format: str) -> str:
    """Fold case/whitespace and resolve aliases to a canonical format name.

    Raises :class:`UnsupportedExportFormatError` if the (normalized) format is
    not a supported canonical format - this is the R23.5 reject gate and runs
    before any storage access, so no product is produced.
    """
    if not isinstance(export_format, str):
        raise UnsupportedExportFormatError(
            f"unsupported export format {export_format!r}; "
            f"supported formats: {_supported_display()}"
        )
    key = export_format.strip().lower()
    canonical = _FORMAT_ALIASES.get(key)
    if canonical is None or canonical not in SUPPORTED_EXPORT_FORMATS:
        raise UnsupportedExportFormatError(
            f"unsupported export format {export_format!r}; "
            f"supported formats: {_supported_display()}"
        )
    return canonical


def _supported_display() -> str:
    """Stable, human-readable rendering of the supported format set."""
    return ", ".join(sorted(SUPPORTED_EXPORT_FORMATS))


def _render(artifact: Artifact, canonical_format: str) -> str:
    """Deterministically render an Artifact's content into ``canonical_format``."""
    if canonical_format == "text":
        return artifact.content
    if canonical_format == "markdown":
        # Front-matter style header + verbatim content (content is preserved).
        return (
            f"# {artifact.artifact_id} (v{artifact.version})\n\n"
            f"{artifact.content}"
        )
    if canonical_format == "json":
        payload = {
            "artifact_id": artifact.artifact_id,
            "version": artifact.version,
            "cycle_seq": artifact.cycle_seq,
            "content": artifact.content,
            "created_at": artifact.created_at.isoformat(timespec="milliseconds"),
        }
        # sort_keys + ensure_ascii=False -> deterministic, unicode-safe output.
        return json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2)
    if canonical_format == "html":
        title = html.escape(f"{artifact.artifact_id} (v{artifact.version})")
        body = html.escape(artifact.content)
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n<head>\n'
            '<meta charset="utf-8">\n'
            f"<title>{title}</title>\n"
            "</head>\n<body>\n"
            f"<pre>{body}</pre>\n"
            "</body>\n</html>"
        )
    # Unreachable: canonical_format is validated against SUPPORTED_EXPORT_FORMATS.
    raise UnsupportedExportFormatError(
        f"unsupported export format {canonical_format!r}; "
        f"supported formats: {_supported_display()}"
    )


class ArtifactExporter:
    """Deterministic exporter for an Artifact's *current* version (R23.3-23.5).

    Reuses an :class:`ArtifactRepository` for all versioning/retrieval; this
    class adds only format validation and deterministic rendering. No AI and no
    network access are involved.
    """

    def __init__(self, repository: ArtifactRepository) -> None:
        self._repo = repository

    @staticmethod
    def supported_formats() -> frozenset[str]:
        """Return the canonical set of supported export formats (R23.5)."""
        return SUPPORTED_EXPORT_FORMATS

    @staticmethod
    def is_supported(export_format: str) -> bool:
        """Whether ``export_format`` (with case/alias folding) is supported."""
        try:
            _normalize_format(export_format)
        except UnsupportedExportFormatError:
            return False
        return True

    def export(self, artifact_id: str, export_format: str) -> ExportResult:
        """Export the current version of ``artifact_id`` in ``export_format``.

        Order of operations (both rejection paths produce no product):

        1. **R23.5** - validate the format first (no storage access). An
           unsupported format raises :class:`UnsupportedExportFormatError`.
        2. **R23.4** - fetch the current version via
           :meth:`ArtifactRepository.get_latest`. A missing Artifact raises
           :class:`ArtifactNotFoundError`.
        3. **R23.3** - deterministically render the current version and return
           an :class:`ExportResult`.
        """
        # R23.5: reject unsupported formats before touching storage.
        canonical = _normalize_format(export_format)

        # R23.4: reject export of a non-existent Artifact (no product).
        artifact = self._repo.get_latest(artifact_id)
        if artifact is None:
            raise ArtifactNotFoundError(
                f"cannot export artifact {artifact_id!r}: no such artifact"
            )

        # R23.3: render the current (highest) version deterministically.
        content = _render(artifact, canonical)
        return ExportResult(
            artifact_id=artifact.artifact_id,
            version=artifact.version,
            format=canonical,
            media_type=_FORMAT_MEDIA_TYPE[canonical],
            filename=f"{artifact.artifact_id}.{_FORMAT_EXTENSION[canonical]}",
            content=content,
        )


__all__ = [
    "SUPPORTED_EXPORT_FORMATS",
    "ArtifactExporter",
    "ExportResult",
    "ArtifactExportError",
    "ArtifactNotFoundError",
    "UnsupportedExportFormatError",
]
