"""Unit tests for versioned Artifact persistence (spec task 21.1).

Covers Requirement 23 persistence semantics against a real on-disk SQLite
database and the existing ``artifacts`` table (schema is reused, never
recreated):

* R23.1 - content + owning Cycle sequence + a strictly monotonically
  increasing version number are persisted on every save;
* R23.2 - at least the most recent 50 versions are retained and any retained
  version round-trips byte-for-byte by version number;
* R23.6 - a storage failure during save is reported and leaves the previous
  successfully-saved version unchanged (fault is injected, per design EDGE_CASE).
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.persistence import (
    ArtifactRepository,
    ArtifactSaveError,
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


# --- R23.1 version-on-write & monotonicity -----------------------------------
def test_first_save_starts_at_version_1(repo) -> None:
    art = repo.save("draft", "content v1", cycle_seq=0)
    assert art.version == 1
    assert art.cycle_seq == 0
    assert art.content == "content v1"


def test_versions_strictly_monotonic(repo) -> None:
    versions = [repo.save("draft", f"v{i}", cycle_seq=i).version for i in range(5)]
    assert versions == [1, 2, 3, 4, 5]
    assert repo.latest_version("draft") == 5


def test_cycle_seq_is_persisted(repo) -> None:
    repo.save("draft", "body", cycle_seq=7)
    fetched = repo.get_latest("draft")
    assert fetched is not None
    assert fetched.cycle_seq == 7


def test_distinct_artifacts_have_independent_version_lines(repo) -> None:
    repo.save("a", "a1")
    repo.save("a", "a2")
    repo.save("b", "b1")
    assert repo.latest_version("a") == 2
    assert repo.latest_version("b") == 1


def test_latest_version_none_for_unknown_artifact(repo) -> None:
    assert repo.latest_version("nope") is None
    assert repo.get_latest("nope") is None


# --- R23.2 round-trip retrieval by version -----------------------------------
def test_get_by_version_round_trips_content(repo) -> None:
    saved = [repo.save("draft", f"payload-{i}") for i in range(10)]
    for art in saved:
        fetched = repo.get("draft", art.version)
        assert fetched is not None
        assert fetched.content == art.content  # round-trip identical
        assert fetched.version == art.version


def test_get_unknown_version_returns_none(repo) -> None:
    repo.save("draft", "only")
    assert repo.get("draft", 999) is None


# --- R23.2 retain at least the most recent 50 versions -----------------------
def test_retains_at_least_50_versions(repo) -> None:
    for i in range(120):
        repo.save("draft", f"v{i}")
    # Latest is strictly monotonic at 120 even after pruning older versions.
    assert repo.latest_version("draft") == 120
    # At least the most recent 50 are retained...
    assert repo.retained_count("draft") >= 50
    versions = repo.list_versions("draft")
    # ...and the most recent 50 (71..120) are all retrievable and consistent.
    for v in range(71, 121):
        assert v in versions
        fetched = repo.get("draft", v)
        assert fetched is not None
        assert fetched.content == f"v{v - 1}"


def test_fewer_than_50_saves_retains_all(repo) -> None:
    for i in range(30):
        repo.save("draft", f"v{i}")
    assert repo.retained_count("draft") == 30
    assert repo.list_versions("draft") == list(range(1, 31))


def test_custom_retention_limit_clamped_to_floor(conn) -> None:
    # A retention_limit below the floor is clamped to 50 (R23.2).
    r = ArtifactRepository(conn, retention_limit=5)
    for i in range(60):
        r.save("draft", f"v{i}")
    assert r.retained_count("draft") >= 50


# --- R23.6 storage failure preserves previous version ------------------------
class _FailingConn:
    """A connection proxy that fails INSERTs into ``artifacts`` (fault injection).

    Delegates every operation to a real connection except an ``INSERT INTO
    artifacts`` execute, which raises :class:`sqlite3.OperationalError` to
    simulate storage becoming unavailable mid-save (design EDGE_CASE R23.6).
    """

    def __init__(self, real: sqlite3.Connection) -> None:
        self._real = real
        self.armed = False

    def execute(self, sql: str, *args, **kwargs):
        if self.armed and "INSERT INTO artifacts" in sql:
            raise sqlite3.OperationalError("disk I/O error (injected)")
        return self._real.execute(sql, *args, **kwargs)

    def commit(self) -> None:
        self._real.commit()

    def rollback(self) -> None:
        self._real.rollback()


def test_save_failure_preserves_previous_version(conn) -> None:
    proxy = _FailingConn(conn)
    repo = ArtifactRepository(proxy)  # type: ignore[arg-type]

    repo.save("draft", "good v1", cycle_seq=1)
    assert repo.latest_version("draft") == 1

    # Arm the injected storage failure for the next save.
    proxy.armed = True
    with pytest.raises(ArtifactSaveError):
        repo.save("draft", "doomed v2", cycle_seq=2)

    # R23.6: previous successfully-saved version is unchanged; no new version.
    proxy.armed = False
    assert repo.latest_version("draft") == 1
    fetched = repo.get("draft", 1)
    assert fetched is not None
    assert fetched.content == "good v1"
    assert repo.get("draft", 2) is None
    assert repo.retained_count("draft") == 1


def test_save_can_resume_after_a_failed_save(conn) -> None:
    proxy = _FailingConn(conn)
    repo = ArtifactRepository(proxy)  # type: ignore[arg-type]

    repo.save("draft", "v1")
    proxy.armed = True
    with pytest.raises(ArtifactSaveError):
        repo.save("draft", "v2-fails")
    proxy.armed = False

    # The next successful save continues monotonic versioning from the durable
    # MAX (still 1), so it becomes version 2 - no gap, no duplicate.
    art = repo.save("draft", "v2-ok")
    assert art.version == 2
    assert repo.get("draft", 2).content == "v2-ok"
