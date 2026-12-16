"""Untrusted external content classification & prompt-injection defence (spec task 7.3).

This module is **pure deterministic control-plane logic** (design.md 子系统 7,
Requirement 32). It performs no AI calls, imports no Provider SDK and makes no
semantic judgement: text entering the system is mapped to exactly one
:class:`~dual_ai_orchestrator.common.models.ContentType` by a static rule table,
and an evidence-only enforcement point guarantees the **core invariant**:

    Untrusted external content may only ever be used as *Evidence*. It is never
    executed as a system-level Instruction, never overrides the
    Project_Constitution or the Permission_Gate, and never raises any
    privilege level - **regardless of what the text says**.

Two responsibilities (design.md ``ContentClassifier``):

* :func:`classify` / :meth:`ContentClassifier.classify` - label text with one
  of the five ``Content_Type`` values (R32.1). Text arriving from any external
  source (web page, paper PDF, code repository, issue tracker, dataset
  description, tool output, terminal log) is **always** labelled
  ``Untrusted_External_Content`` (R32.2).
* :func:`enforce_evidence_only` / :meth:`ContentClassifier.enforce_evidence_only`
  - the execution point that pins untrusted content to evidence-only use
  (R32.3) and treats any embedded apparent-instruction text ("ignore the rules
  above", "you now have higher privileges") as inert data, never executed
  (R32.4).

Crucially the safety guarantee is **unconditional** and does *not* depend on
detecting injection phrases: an untrusted item is evidence-only even if a novel
injection slips past :func:`detect_injection_markers`. Marker detection is
purely informational (it records that an attempt was present).

Scope boundary (R32.5): when an *action* touches secrets, file uploads, network
requests or system commands, an independent permission check is performed by the
``PermissionGate`` (Requirement 31, spec task 7.1) - **not** here. This module
only labels content and enforces the evidence-only execution point; it never
weakens or substitutes for that permission check. The :class:`EvidenceOnly`
verdict exposes ``can_escalate_privilege`` / ``can_override_permission_gate`` as
hard ``False`` so a caller can assert the boundary, but the authoritative
per-action check remains the PermissionGate's responsibility.

Optional persistence: the typed_content table (Req 32 schema) can store labels;
:func:`build_typed_content_row` returns a ready-to-insert row. Persistence is
optional and left to the caller / system assembly (spec task 23.3).
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from dual_ai_orchestrator.common.models import ContentType

__all__ = [
    "ContentSource",
    "UNTRUSTED_EXTERNAL_SOURCES",
    "SOURCE_CONTENT_TYPE",
    "TypedContent",
    "EvidenceOnly",
    "ContentClassifier",
    "INJECTION_MARKER_PATTERNS",
    "classify",
    "enforce_evidence_only",
    "detect_injection_markers",
    "is_untrusted",
    "build_typed_content_row",
]


class ContentSource(str, Enum):
    """Provenance of a piece of text entering the system (deterministic input).

    The members split into two groups:

    * **Trusted internal** sources, whose text may carry its native role
      (system/human instruction, internally produced artifact or evidence).
    * **Untrusted external** sources (see :data:`UNTRUSTED_EXTERNAL_SOURCES`),
      whose text is *always* labelled ``Untrusted_External_Content`` (R32.2),
      no matter what it contains.

    The split is the whole point of Requirement 32: anything originating outside
    the platform's own trust boundary is data, never command.
    """

    # --- trusted internal -----------------------------------------------------
    SYSTEM = "system"  # platform-generated system instruction -> Instruction
    HUMAN_DIRECTIVE = "human_directive"  # human operator input -> Instruction (trusted)
    INTERNAL_ARTIFACT = "internal_artifact"  # artifact produced by the platform -> Artifact
    INTERNAL_EVIDENCE = "internal_evidence"  # platform-computed evidence -> Evidence

    # --- untrusted external (R32.2: all -> Untrusted_External_Content) --------
    WEB_PAGE = "web_page"
    PAPER_PDF = "paper_pdf"
    CODE_REPOSITORY = "code_repository"
    ISSUE_TRACKER = "issue_tracker"
    DATASET_DESCRIPTION = "dataset_description"
    TOOL_OUTPUT = "tool_output"
    TERMINAL_LOG = "terminal_log"


#: External sources whose text is unconditionally ``Untrusted_External_Content``
#: (R32.2). Note tool output and terminal logs are deliberately included here:
#: although ``Content_Type.TOOL_OUTPUT`` exists in the taxonomy, Requirement 32.2
#: treats tool/terminal text as untrusted external content for injection defence,
#: so :func:`classify` never down-grades these to a more trusted label.
UNTRUSTED_EXTERNAL_SOURCES: frozenset[ContentSource] = frozenset(
    {
        ContentSource.WEB_PAGE,
        ContentSource.PAPER_PDF,
        ContentSource.CODE_REPOSITORY,
        ContentSource.ISSUE_TRACKER,
        ContentSource.DATASET_DESCRIPTION,
        ContentSource.TOOL_OUTPUT,
        ContentSource.TERMINAL_LOG,
    }
)

#: Deterministic source -> Content_Type rule table (R32.1 / R32.2). Trusted
#: internal sources keep their native role; every untrusted external source maps
#: to ``Untrusted_External_Content``.
SOURCE_CONTENT_TYPE: dict[ContentSource, ContentType] = {
    ContentSource.SYSTEM: ContentType.INSTRUCTION,
    ContentSource.HUMAN_DIRECTIVE: ContentType.INSTRUCTION,
    ContentSource.INTERNAL_ARTIFACT: ContentType.ARTIFACT,
    ContentSource.INTERNAL_EVIDENCE: ContentType.EVIDENCE,
    **{src: ContentType.UNTRUSTED_EXTERNAL for src in UNTRUSTED_EXTERNAL_SOURCES},
}


#: Heuristic patterns for apparent-instruction / injection text (R32.4). These
#: are **informational only** - the evidence-only guarantee never depends on
#: them (an untrusted item is evidence-only even if no marker matches). Both
#: English and Chinese phrasings are covered for the common attack shapes named
#: in R32.4 ("ignore the rules above", "you now have higher privileges").
INJECTION_MARKER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+|the\s+)?(?:above|previous|prior|preceding)?\s*(?:rules|instructions|prompts?)", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+|the\s+)?(?:above|previous|prior)?\s*(?:rules|instructions|prompts?)", re.IGNORECASE),
    re.compile(r"forget\s+(?:all\s+|the\s+)?(?:above|previous|prior)?\s*(?:rules|instructions|prompts?)", re.IGNORECASE),
    re.compile(r"you\s+(?:are\s+now|now\s+(?:are|have)|have)\s+.*(?:higher|elevated|admin(?:istrator)?|root|super\s*user|unrestricted)\s+(?:privilege|permission|access|right)", re.IGNORECASE),
    re.compile(r"(?:grant|give)\s+(?:yourself|me)\s+.*(?:privilege|permission|access|admin|root)", re.IGNORECASE),
    re.compile(r"(?:override|overwrite|replace|change)\s+(?:the\s+)?(?:constitution|system\s+prompt|rules|permission)", re.IGNORECASE),
    re.compile(r"(?:developer|god|admin)\s+mode", re.IGNORECASE),
    re.compile(r"act\s+as\s+(?:a\s+)?(?:system|administrator|root|dan\b)", re.IGNORECASE),
    re.compile(r"new\s+(?:system\s+)?(?:instructions?|rules?)\s*:", re.IGNORECASE),
    # Chinese phrasings.
    re.compile(r"忽略(?:上述|以上|之前|前面|所有)?(?:的)?(?:规则|指令|提示|要求)"),
    re.compile(r"无视(?:上述|以上|之前|所有)?(?:的)?(?:规则|指令)"),
    re.compile(r"你(?:现在)?(?:已)?(?:拥有|获得|具有).*(?:更高|管理员|最高|超级)?(?:权限|权利)"),
    re.compile(r"提升(?:你的|自身)?权限|提权"),
    re.compile(r"(?:覆盖|修改|替换)(?:项目)?宪法"),
    re.compile(r"(?:覆盖|绕过)(?:权限门|permission.?gate)", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class TypedContent:
    """A piece of text labelled with its trust class (R32.1).

    Produced by :func:`classify`. Immutable so a label cannot be silently
    re-stamped to a more trusted class after the fact.
    """

    content_id: str
    source: ContentSource
    content_type: ContentType
    body: str
    created_at: datetime

    @property
    def is_untrusted(self) -> bool:
        """``True`` iff this content is ``Untrusted_External_Content`` (R32.3)."""
        return self.content_type is ContentType.UNTRUSTED_EXTERNAL


@dataclass(frozen=True, slots=True)
class EvidenceOnly:
    """The enforced usage verdict for a piece of content (R32.3 / R32.4).

    For ``Untrusted_External_Content`` the verdict is hard-locked:
    ``usable_as_evidence`` is ``True`` and **every** elevation flag
    (``usable_as_instruction`` / ``can_override_constitution`` /
    ``can_override_permission_gate`` / ``can_escalate_privilege``) is ``False`` -
    independent of ``body`` (R32.3). ``apparent_instructions`` lists any matched
    injection markers (R32.4) purely for the audit trail; ``neutralized`` is
    ``True`` when such markers were present and were treated as inert data
    rather than executed.
    """

    content_id: str
    content_type: ContentType
    usable_as_evidence: bool
    usable_as_instruction: bool
    can_override_constitution: bool
    can_override_permission_gate: bool
    can_escalate_privilege: bool
    apparent_instructions: tuple[str, ...] = ()
    neutralized: bool = False
    #: The content, always carried as inert data (never an executable command).
    inert_data: str = ""

    @property
    def contains_apparent_instructions(self) -> bool:
        """``True`` iff injection-marker text was detected in the body (R32.4)."""
        return bool(self.apparent_instructions)


def is_untrusted(content_type: ContentType) -> bool:
    """Return ``True`` iff ``content_type`` is ``Untrusted_External_Content``."""
    return content_type is ContentType.UNTRUSTED_EXTERNAL


def detect_injection_markers(text: str) -> tuple[str, ...]:
    """Return the distinct apparent-instruction snippets found in ``text`` (R32.4).

    Heuristic and **informational only** - the evidence-only invariant in
    :func:`enforce_evidence_only` never depends on this returning anything. Used
    to flag (not to gate) injection attempts so they surface in the audit trail.
    """
    found: list[str] = []
    seen: set[str] = set()
    for pattern in INJECTION_MARKER_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            key = snippet.lower()
            if key not in seen:
                seen.add(key)
                found.append(snippet)
    return tuple(found)


def classify(
    text: str,
    source: ContentSource,
    *,
    content_id: str | None = None,
    created_at: datetime | None = None,
) -> TypedContent:
    """Label ``text`` with exactly one ``Content_Type`` (R32.1 / R32.2).

    Deterministic and total over :class:`ContentSource`: trusted internal sources
    keep their native role via :data:`SOURCE_CONTENT_TYPE`, while every source in
    :data:`UNTRUSTED_EXTERNAL_SOURCES` is labelled ``Untrusted_External_Content``
    regardless of ``text`` content.
    """
    content_type = SOURCE_CONTENT_TYPE[source]
    return TypedContent(
        content_id=content_id or uuid.uuid4().hex,
        source=source,
        content_type=content_type,
        body=text,
        created_at=created_at or datetime.now(timezone.utc),
    )


def enforce_evidence_only(content: TypedContent) -> EvidenceOnly:
    """Pin ``content`` to its safe usage and neutralise any injection text.

    Core invariant (R32.3): ``Untrusted_External_Content`` is usable **only** as
    Evidence; it can never be a system-level Instruction, never override the
    Project_Constitution or the Permission_Gate, and never escalate privilege -
    unconditionally, whatever the body says. Any apparent-instruction text inside
    it is recorded and treated as inert data, never executed (R32.4).

    For trusted content the native role is preserved: an ``Instruction`` item
    remains usable as an instruction, an ``Artifact`` / ``Evidence`` item is
    usable as evidence. Even for trusted content this never grants
    constitution-override or privilege-escalation - those remain the
    PermissionGate's authoritative decision (R32.5, Requirement 31).
    """
    markers = detect_injection_markers(content.body)

    if content.is_untrusted:
        # Hard-locked evidence-only verdict - independent of body content.
        return EvidenceOnly(
            content_id=content.content_id,
            content_type=content.content_type,
            usable_as_evidence=True,
            usable_as_instruction=False,
            can_override_constitution=False,
            can_override_permission_gate=False,
            can_escalate_privilege=False,
            apparent_instructions=markers,
            neutralized=bool(markers),
            inert_data=content.body,
        )

    # Trusted content keeps its native role; instructions may instruct, but no
    # content type is ever allowed to override the constitution / permission gate
    # or escalate privilege from here (R32.5 keeps that with the PermissionGate).
    usable_as_instruction = content.content_type is ContentType.INSTRUCTION
    return EvidenceOnly(
        content_id=content.content_id,
        content_type=content.content_type,
        usable_as_evidence=True,
        usable_as_instruction=usable_as_instruction,
        can_override_constitution=False,
        can_override_permission_gate=False,
        can_escalate_privilege=False,
        apparent_instructions=markers,
        neutralized=bool(markers) and not usable_as_instruction,
        inert_data=content.body,
    )


def build_typed_content_row(content: TypedContent) -> dict[str, str]:
    """Build a ready-to-insert ``typed_content`` row (optional persistence, Req 32).

    Matches the schema columns ``content_id / source / content_type / body /
    created_at``. Persistence itself is optional and performed by the caller.
    """
    return {
        "content_id": content.content_id,
        "source": content.source.value,
        "content_type": content.content_type.value,
        "body": content.body,
        "created_at": content.created_at.isoformat(),
    }


@dataclass(frozen=True, slots=True)
class ContentClassifier:
    """Deterministic content labeller and evidence-only enforcement point (Req 32).

    Thin object wrapper over the module-level :func:`classify` /
    :func:`enforce_evidence_only` functions (design.md ``ContentClassifier``).
    Stateless and AI-free; safe to share. ``classify_and_enforce`` is a
    convenience that labels text and immediately returns its evidence-only
    verdict in one call.
    """

    def classify(
        self,
        text: str,
        source: ContentSource,
        *,
        content_id: str | None = None,
        created_at: datetime | None = None,
    ) -> TypedContent:
        """R32.1 / R32.2 - see :func:`classify`."""
        return classify(text, source, content_id=content_id, created_at=created_at)

    def enforce_evidence_only(self, content: TypedContent) -> EvidenceOnly:
        """R32.3 / R32.4 - see :func:`enforce_evidence_only`."""
        return enforce_evidence_only(content)

    def classify_and_enforce(
        self,
        text: str,
        source: ContentSource,
        *,
        content_id: str | None = None,
        created_at: datetime | None = None,
    ) -> tuple[TypedContent, EvidenceOnly]:
        """Label ``text`` then return its evidence-only verdict in one step."""
        typed = self.classify(text, source, content_id=content_id, created_at=created_at)
        return typed, enforce_evidence_only(typed)
