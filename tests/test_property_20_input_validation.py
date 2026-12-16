"""Property 20 - input validation: out-of-bounds config is always rejected and
the original value is preserved (spec task 11.3).

# Feature: dual-ai-research-orchestrator, Property 20

**Validates: Requirements 1.2, 1.6, 1.7, 1.8, 2.2, 2.7, 21.5, 23.5**

A single correctness property - "an out-of-bounds / malformed configuration input
is rejected and nothing is created or mutated" - exercised across the four
configuration entry points it governs:

* Project creation (R1.2 / R1.6 / R1.7 / R1.8) via :class:`ProjectService`;
* Project constitution create / amend (R2.2 / R2.7) via :class:`ConstitutionService`;
* Human Directive (R21.5) via :class:`HumanControl`;
* Artifact export format (R23.5) via :class:`ArtifactExporter`.

Provider calls are not involved here; all four entry points are deterministic
control-plane validators, so the property needs no fake adapter / stub.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    ResourceConstraint,
)
from dual_ai_orchestrator.control_plane import HumanControl
from dual_ai_orchestrator.persistence import (
    ArtifactExporter,
    ArtifactRepository,
    ConstitutionRepository,
    ConstitutionService,
    ProjectRepository,
    ProjectService,
    SUPPORTED_EXPORT_FORMATS,
    UnsupportedExportFormatError,
    init_db,
)

_NOW = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

# Two distinct, valid provider refs (Executor != Supervisor instance, R1.6).
_EXEC = {"provider": "openai", "model": "gpt-4o"}
_SUP = {"provider": "anthropic", "model": "claude-3-5-sonnet"}
_ARTIFACT = "claim_tree"


def _fresh_db() -> sqlite3.Connection:
    """A fresh, isolated in-memory database per Hypothesis example."""
    return init_db()


# ---------------------------------------------------------------------------
# Facet 1 - project creation: out-of-bounds field rejected, nothing persisted
#           (R1.2 / R1.6 / R1.7 / R1.8)
# ---------------------------------------------------------------------------

# Each entry injects ONE invalid value into an otherwise valid create request.
_INVALID_PROJECT_FIELDS = st.sampled_from(
    [
        ("goal", None),  # R1.2 missing
        ("goal", ""),  # R1.2 empty
        ("goal", "x" * 2001),  # R1.1/R1.2 over max length
        ("field", None),  # R1.2 missing
        ("field", "y" * 501),  # over max length
        ("artifact_type", None),  # R1.2 missing
        ("artifact_type", "not_a_real_type"),  # R1.8 not in predefined set
        ("iteration_limit", 0),  # R1.7 out of range
        ("iteration_limit", -1),  # R1.7 out of range
        ("iteration_limit", 101),  # R1.7 out of range
        ("iteration_limit", "20"),  # R1.7 non-integer
        ("iteration_limit", 20.5),  # R1.7 non-integer
        ("iteration_limit", True),  # R1.7 bool is not a valid integer
        ("executor_provider", None),  # R1.2 missing provider
        ("executor_provider", {"provider": "", "model": "m"}),  # R1.2 invalid ref
        ("__duplicate_models__", True),  # R1.6 Executor == Supervisor instance
    ]
)


@settings(max_examples=100)
@given(invalid=_INVALID_PROJECT_FIELDS)
def test_project_out_of_bounds_rejected_and_not_persisted(invalid) -> None:
    field, value = invalid
    conn = _fresh_db()
    try:
        service = ProjectService(ProjectRepository(conn))
        kwargs = dict(
            goal="diagnose memory failure",
            field="vision-language models",
            artifact_type=_ARTIFACT,
            executor_provider=dict(_EXEC),
            supervisor_provider=dict(_SUP),
        )
        if field == "__duplicate_models__":
            # R1.6: Executor and Supervisor share the same model instance.
            kwargs["executor_provider"] = dict(_EXEC)
            kwargs["supervisor_provider"] = dict(_EXEC)
        else:
            kwargs[field] = value

        result = service.create_project(**kwargs)

        # rejected ...
        assert result.ok is False
        assert result.errors  # at least one structured error
        assert result.project is None and result.project_id is None
        # ... and nothing persisted (R1.2 / R1.7 / R1.8: preserve original state).
        assert conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Facet 2 - constitution: invalid create rejected (R2.2); invalid amend leaves
#           the original version unchanged (R2.7)
# ---------------------------------------------------------------------------

_REQUIRED_CONSTITUTION_TEXT = st.sampled_from(
    ["identity", "central_question", "primary_claim", "publication_target", "ethics_policy"]
)
_EMPTY_OR_NONE = st.sampled_from([None, ""])


def _valid_constitution_kwargs() -> dict:
    return dict(
        identity="researcher",
        central_question="why does SAM2 lose memory?",
        primary_claim="memory bank overflow",
        publication_target="CVPR 2026",
        ethics_policy="no fabrication",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.INTERPRETATION),
        priority=["correctness"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )


@settings(max_examples=100)
@given(field=_REQUIRED_CONSTITUTION_TEXT, bad=_EMPTY_OR_NONE)
def test_constitution_invalid_create_rejected_nothing_persisted(field, bad) -> None:
    conn = _fresh_db()
    try:
        service = ConstitutionService(ConstitutionRepository(conn))
        kwargs = _valid_constitution_kwargs()
        kwargs[field] = bad
        result = service.create_constitution("proj-1", **kwargs)

        assert result.ok is False  # R2.2 rejected
        assert result.errors
        # nothing persisted: no version exists for the project.
        assert service.effective_version("proj-1") is None
    finally:
        conn.close()


@settings(max_examples=100)
@given(field=_REQUIRED_CONSTITUTION_TEXT, bad=_EMPTY_OR_NONE)
def test_constitution_invalid_amend_preserves_original(field, bad) -> None:
    conn = _fresh_db()
    try:
        service = ConstitutionService(ConstitutionRepository(conn))
        created = service.create_constitution("proj-1", **_valid_constitution_kwargs())
        assert created.ok is True and created.version == 1
        original = service.active_constitution("proj-1")

        # An amendment that blanks a required field must be rejected and the
        # existing constitution preserved unchanged (R2.7).
        result = service.amend_constitution(
            "proj-1", session_status="PAUSED", **{field: bad}
        )
        assert result.ok is False
        # still version 1, byte-for-byte the original.
        assert service.effective_version("proj-1") == 1
        assert service.active_constitution("proj-1") == original
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Facet 3 - human Directive length bounds (R21.5): empty / over-length rejected,
#           Project context (event stream) unchanged.
# ---------------------------------------------------------------------------

# Out-of-bounds directive lengths: empty (0) and over the 10000 max.
_INVALID_DIRECTIVE = st.one_of(
    st.just(""),
    st.integers(min_value=10001, max_value=10050).map(lambda n: "x" * n),
)


def _seed_paused_session(conn: sqlite3.Connection, session_id: str) -> None:
    conn.execute(
        """
        INSERT INTO work_sessions
            (session_id, project_id, status, completed_cycles, iteration_limit, updated_at)
        VALUES (?, 'proj-1', 'PAUSED', 0, 20, ?)
        """,
        (session_id, _NOW.isoformat(timespec="milliseconds")),
    )
    conn.commit()


@settings(max_examples=100)
@given(text=_INVALID_DIRECTIVE)
def test_human_directive_out_of_bounds_rejected_context_unchanged(text) -> None:
    conn = _fresh_db()
    try:
        session_id = "sess-1"
        _seed_paused_session(conn, session_id)
        before = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

        result = HumanControl(conn).add_human_directive(session_id, text)

        assert result.ok is False  # R21.5 rejected
        assert result.directive_id is None and result.event_id is None
        # no event appended -> Project context unchanged (R21.5).
        after = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert after == before
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Facet 4 - artifact export format (R23.5): unsupported format rejected, no
#           export product produced.
# ---------------------------------------------------------------------------

# Random tokens that are NOT a supported export format/alias.
_UNSUPPORTED_FORMAT = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=12
).filter(lambda s: s.strip().lower() not in {"markdown", "md", "json", "text", "txt", "plain", "html", "htm"})


@settings(max_examples=100)
@given(fmt=_UNSUPPORTED_FORMAT)
def test_artifact_export_unsupported_format_rejected_no_product(fmt) -> None:
    conn = _fresh_db()
    try:
        repo = ArtifactRepository(conn)
        repo.save("draft", "body")  # a valid current version exists
        exporter = ArtifactExporter(repo)

        assert exporter.is_supported(fmt) is False
        try:
            exporter.export("draft", fmt)
        except UnsupportedExportFormatError:
            pass  # R23.5: rejected, and no ExportResult (no product) returned.
        else:
            raise AssertionError("unsupported export format was not rejected")
        # the supported set never includes the generated token.
        assert fmt.strip().lower() not in SUPPORTED_EXPORT_FORMATS
    finally:
        conn.close()
