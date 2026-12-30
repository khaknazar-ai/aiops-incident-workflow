from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import text

from agentops.persistence import BrowserSessionRevocationRepository, Database


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def test_session_revocation_is_idempotent_and_rollback_does_not_end_session():
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    digest = _digest("public-revocation-fixture")
    with pytest.raises(RuntimeError, match="rollback"):
        with database.session() as session:
            BrowserSessionRevocationRepository(session).revoke(digest, expires_at=1000, now=100)
            raise RuntimeError("rollback")
    with database.session() as session:
        repository = BrowserSessionRevocationRepository(session)
        assert not repository.is_revoked(digest)
        repository.revoke(digest, expires_at=1000, now=100)
        repository.revoke(digest, expires_at=1000, now=200)
    with database.session() as session:
        assert BrowserSessionRevocationRepository(session).is_revoked(digest)
        assert (
            session.execute(text("SELECT count(*) FROM browser_session_revocations")).scalar_one()
            == 1
        )


def test_cleanup_is_bounded_and_keeps_live_or_grace_period_revocations():
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    with database.session() as session:
        repo = BrowserSessionRevocationRepository(session)
        for index in range(225):
            repo.revoke(_digest(f"old-{index}"), expires_at=1000, now=100)
        repo.revoke(_digest("grace"), expires_at=1999, now=100)
        repo.revoke(_digest("live"), expires_at=3000, now=100)
    with database.session() as session:
        repo = BrowserSessionRevocationRepository(session)
        assert repo.prune_expired(2000) == 200
        assert repo.is_revoked(_digest("grace")) and repo.is_revoked(_digest("live"))
    with database.session() as session:
        repo = BrowserSessionRevocationRepository(session)
        assert repo.prune_expired(2000) == 25
        assert repo.prune_expired(2000) == 0
        assert repo.is_revoked(_digest("grace")) and repo.is_revoked(_digest("live"))


def test_concurrent_independent_sqlite_connections_revoke_once(tmp_path):
    url = "sqlite+pysqlite:///" + (tmp_path / "revocations.sqlite").as_posix()
    first, second = Database(url), Database(url)
    first.create_schema()
    digest = _digest("concurrent fixture")

    def revoke(database):
        with database.session() as session:
            BrowserSessionRevocationRepository(session).revoke(digest, expires_at=5000, now=1000)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(revoke, (first, second)))
    with first.session() as session:
        assert (
            session.execute(text("SELECT count(*) FROM browser_session_revocations")).scalar_one()
            == 1
        )
    first.engine.dispose()
    second.engine.dispose()
