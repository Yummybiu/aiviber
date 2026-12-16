"""Versioned Artifact persistence (spec task 21.1).

Implements the persistence half of Requirement 23 on top of the existing
``artifacts`` table created by :mod:`dual_ai_orchestrator.persistence.schema`.
This module **reuses** the shared SQLite connection and never issues DDL - it
does not recreate the schema.

Guarantees (Requirement 23 / design.md "SQLite 表设计" + 异常处理表):

* **R23.1 - version-on-write.** Every :meth:`ArtifactRepository.save` persists
  the Artifact content together with its owning Cycle sequence number and a
  freshly allocated version number. The version is ``MAX(version) + 1`` for that
  ``artifact_id`` (or ``1`` for a brand-new artifact), so versions for one
  artifact are **strictly monotonically increasing** even across pruning and
  process restarts (``MAX`` is read from durable state).
* **R23.2 - retain >= 50, round-trip retrievable.** At least the most recent
  :data:`ArtifactRepository.MIN_RETAINED_VERSIONS` (50) versions are retained
  and any retained version can be fetched back by version number, byte-for-byte
  identical to what was written (round-trip consistency).
* **R23.6 - save failure preserves the previous version.** A save runs in a
  single transaction (insert + retention prune). If the underlying storage is
  unavailable, the transaction is rolled back and :class:`ArtifactSaveError` is
  raised, leaving the Artifact's previous successfully-saved version untouched.

Export / format validation is spec task 21.3 and is intentionally **not**
implemented here.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from dual_ai_orchestrator.common.models import Artifact


class ArtifactSaveError(RuntimeError):
    """Raised when persisting an Artifact version fails (R23.6).

    Signals that the save did not take effect; the database has been rolled
    back to its prior consistent state and the Artifact's previous
    successfully-saved version is preserved unchanged.
    """


def _dt_to_text(dt: datetime) -> str:
    """Serialize a datetime to ISO-8601 text with millisecond precision."""
    return dt.isoformat(timespec="milliseconds")


def _text_to_dt(text: str) -> datetime:
    """Parse ISO-8601 text back to a datetime."""
    return datetime.fromisoformat(text)


class ArtifactRepository:
    """Append-versioned writer/reader over the ``artifacts`` table (Req 23).

    The caller owns the :class:`sqlite3.Connection` lifecycle; this repository
    neither opens nor closes it, and never issues DDL (schema is reused).

    ``retention_limit`` controls how many of the most recent versions are kept
    per artifact. It is clamped to a floor of :data:`MIN_RETAINED_VERSIONS` so
    the R23.2 "retain at least the most recent 50" guarantee always holds.
    """

    #: R23.2 floor: at least the most recent 50 versions are always retained.
    MIN_RETAINED_VERSIONS: int = 50

    def __init__(
        self, conn: sqlite3.Connection, *, retention_limit: int | None = None
    ) -> None:
        self._conn = conn
        limit = self.MIN_RETAINED_VERSIONS if retention_limit is None else retention_limit
        # Never retain fewer than the R23.2 floor.
        self._retention_limit = max(limit, self.MIN_RETAINED_VERSIONS)

    # -- reads ---------------------------------------------------------------
    def latest_version(self, artifact_id: str) -> int | None:
        """Return the highest version number for ``artifact_id`` (or ``None``).

        Computed as ``MAX(version)`` over durable state, so it reflects the true
        latest version even after older versions have been pruned.
        """
        row = self._conn.execute(
            "SELECT MAX(version) AS v FROM artifacts WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        return row["v"] if row is not None and row["v"] is not None else None

    def get(self, artifact_id: str, version: int) -> Artifact | None:
        """Fetch a specific retained version, or ``None`` if absent/pruned."""
        row = self._conn.execute(
            """
            SELECT artifact_id, version, cycle_seq, content, created_at
            FROM artifacts WHERE artifact_id = ? AND version = ?
            """,
            (artifact_id, version),
        ).fetchone()
        return self._row_to_artifact(row) if row is not None else None

    def get_latest(self, artifact_id: str) -> Artifact | None:
        """Fetch the current (highest-version) Artifact, or ``None``."""
        latest = self.latest_version(artifact_id)
        return None if latest is None else self.get(artifact_id, latest)

    def list_versions(self, artifact_id: str) -> list[int]:
        """Return all retained version numbers ascending for ``artifact_id``."""
        rows = self._conn.execute(
            "SELECT version FROM artifacts WHERE artifact_id = ? ORDER BY version ASC",
            (artifact_id,),
        ).fetchall()
        return [r["version"] for r in rows]

    def retained_count(self, artifact_id: str) -> int:
        """Number of currently retained versions for ``artifact_id``."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS c FROM artifacts WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        return row["c"] if row is not None else 0

    # -- write path ----------------------------------------------------------
    def save(
        self,
        artifact_id: str,
        content: str,
        *,
        cycle_seq: int | None = None,
        created_at: datetime | None = None,
    ) -> Artifact:
        """Persist a new version of ``artifact_id`` and return it (R23.1).

        Allocates the next version (``MAX(version) + 1``, or ``1`` for a new
        artifact), then inserts the content + owning Cycle sequence + version
        and prunes any versions older than the most recent ``retention_limit``
        - all within a single transaction (R23.1 / R23.2).

        On a storage failure the transaction is rolled back and
        :class:`ArtifactSaveError` is raised; the previous successfully-saved
        version is left unchanged (R23.6).
        """
        if not artifact_id:
            raise ValueError("artifact_id must be a non-empty string")

        ts = created_at or datetime.now(timezone.utc)
        try:
            # Allocate next version from durable MAX (monotonic, R23.1).
            current = self.latest_version(artifact_id)
            next_version = 1 if current is None else current + 1

            self._conn.execute(
                """
                INSERT INTO artifacts (artifact_id, version, cycle_seq, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (artifact_id, next_version, cycle_seq, content, _dt_to_text(ts)),
            )
            # Retention prune: keep the most recent ``retention_limit`` versions
            # (R23.2 floor of 50). The just-inserted version is always retained
            # because retention_limit >= 50 >= 1.
            cutoff = next_version - self._retention_limit
            if cutoff >= 1:
                self._conn.execute(
                    "DELETE FROM artifacts WHERE artifact_id = ? AND version <= ?",
                    (artifact_id, cutoff),
                )
            self._conn.commit()
        except sqlite3.Error as exc:
            # R23.6: storage unavailable -> roll back, preserve previous version.
            self._conn.rollback()
            raise ArtifactSaveError(
                f"failed to save artifact {artifact_id!r}: {exc}"
            ) from exc

        return Artifact(
            artifact_id=artifact_id,
            version=next_version,
            cycle_seq=cycle_seq,
            content=content,
            created_at=ts,
        )

    # -- internals -----------------------------------------------------------
    @staticmethod
    def _row_to_artifact(row: sqlite3.Row) -> Artifact:
        return Artifact(
            artifact_id=row["artifact_id"],
            version=row["version"],
            cycle_seq=row["cycle_seq"],
            content=row["content"],
            created_at=_text_to_dt(row["created_at"]),
        )


__all__ = ["ArtifactRepository", "ArtifactSaveError"]
