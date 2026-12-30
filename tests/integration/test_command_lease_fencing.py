from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from agentops.persistence import (
    CommandClaimState,
    CommandOutcomeRow,
    Database,
    OutboxClaimError,
    OutboxRepository,
    OutboxRow,
)
from agentops.worker.dispatch import DispatchMessage, FakePublisher, OutboxDispatcher
from agentops.worker.tasks import CommandWorker

NOW = datetime(2026, 10, 13, tzinfo=UTC)


def setup_event(tmp_path):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'commands.sqlite').as_posix()}")
    database.create_schema()
    event_id = uuid4()
    with database.session() as session:
        session.add(
            OutboxRow(
                id=str(event_id),
                event_key="lease-probe",
                event_type="test.command",
                aggregate_type="test",
                aggregate_id=str(uuid4()),
                payload_json={},
                created_at=NOW,
            )
        )
    publisher = FakePublisher()
    OutboxDispatcher(database, publisher, clock=lambda: NOW).dispatch_once()
    return database, event_id, publisher.messages[0]


@pytest.mark.parametrize("worker_lease", [60, 120])
def test_recovery_does_not_spend_attempts_while_original_worker_lease_is_live(
    tmp_path, worker_lease
):
    database, event_id, _ = setup_event(tmp_path)
    try:
        with database.session() as session:
            OutboxRepository(session).claim_command(
                event_id,
                event_key="lease-probe",
                owner_id="worker-a",
                now=NOW + timedelta(seconds=50),
                lease_seconds=worker_lease,
            )
        report = OutboxDispatcher(
            database,
            FakePublisher(),
            clock=lambda: NOW + timedelta(seconds=81),
        ).recover_unprocessed_once()
        assert report.claimed == 0
        with database.session() as session:
            assert session.get(OutboxRow, str(event_id)).dispatch_attempts == 1
    finally:
        database.engine.dispose()


def test_competing_worker_cannot_shorten_an_existing_lease(tmp_path):
    database, event_id, _ = setup_event(tmp_path)
    try:
        with database.session() as session:
            repository = OutboxRepository(session)
            repository.claim_command(
                event_id,
                event_key="lease-probe",
                owner_id="worker-a",
                now=NOW,
                lease_seconds=120,
            )
        with database.session() as session:
            result = OutboxRepository(session).claim_command(
                event_id,
                event_key="lease-probe",
                owner_id="worker-b",
                now=NOW + timedelta(seconds=11),
                lease_seconds=10,
            )
            assert result.state is CommandClaimState.IN_PROGRESS
    finally:
        database.engine.dispose()


@pytest.mark.parametrize("duration", [10, 120])
def test_takeover_uses_recorded_exact_expiry(tmp_path, duration):
    database, event_id, _ = setup_event(tmp_path)
    try:
        with database.session() as session:
            OutboxRepository(session).claim_command(
                event_id,
                event_key="lease-probe",
                owner_id="worker-a",
                now=NOW,
                lease_seconds=duration,
            )
        with database.session() as session:
            result = OutboxRepository(session).claim_command(
                event_id,
                event_key="lease-probe",
                owner_id="worker-b",
                now=NOW + timedelta(seconds=duration),
                lease_seconds=60,
            )
            assert result.state is CommandClaimState.CLAIMED
            row = session.get(OutboxRow, str(event_id))
            assert row.processing_attempts == 2
            assert row.processing_expires_at.replace(tzinfo=UTC) == NOW + timedelta(
                seconds=duration + 60
            )
    finally:
        database.engine.dispose()


def test_claim_refreshes_cached_expired_owner_before_reclaiming(tmp_path):
    database, event_id, _ = setup_event(tmp_path)
    try:
        with database.session() as session:
            OutboxRepository(session).claim_command(
                event_id,
                event_key="lease-probe",
                owner_id="worker-a",
                now=NOW,
                lease_seconds=10,
            )
        with database.session() as stale_session:
            cached = stale_session.get(OutboxRow, str(event_id))
            with database.session() as other:
                OutboxRepository(other).claim_command(
                    event_id,
                    event_key="lease-probe",
                    owner_id="worker-b",
                    now=NOW + timedelta(seconds=11),
                    lease_seconds=120,
                )
            assert cached.processing_owner == "worker-a"
            result = OutboxRepository(stale_session).claim_command(
                event_id,
                event_key="lease-probe",
                owner_id="worker-c",
                now=NOW + timedelta(seconds=12),
                lease_seconds=1,
            )
            assert result.state is CommandClaimState.IN_PROGRESS
            assert cached.processing_owner == "worker-b"
    finally:
        database.engine.dispose()


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("reuse_owner", [False, True])
def test_stale_ack_or_failure_cannot_clear_replacement_owner(
    tmp_path, monkeypatch, fails, reuse_owner
):
    database, event_id, message = setup_event(tmp_path)
    next_owner = "worker-a" if reuse_owner else "worker-b"
    method = "mark_command_failed" if fails else "mark_command_processed"
    original = getattr(OutboxRepository, method)
    clock = [NOW]

    def takeover(self, *args, **kwargs):
        # Keep the old ORM row alive so a plain Session.get returns the stale owner.
        stale = self.session.get(OutboxRow, str(event_id))
        with database.session() as other:
            claim = OutboxRepository(other).claim_command(
                event_id,
                event_key="lease-probe",
                owner_id=next_owner,
                now=clock[0],
                lease_seconds=10,
            )
            assert claim.state is CommandClaimState.CLAIMED
        assert stale.processing_attempts == 1
        return original(self, *args, **kwargs)

    def execute(_message: DispatchMessage):
        clock[0] = NOW + timedelta(seconds=11)
        if fails:
            raise RuntimeError("controlled executor failure")
        return {"completed": True}

    monkeypatch.setattr(OutboxRepository, method, takeover)
    try:
        result = CommandWorker(
            execute,
            database=database,
            owner_id="worker-a",
            lease_seconds=10,
            clock=lambda: clock[0],
        ).handle(message)
        assert result.reason == "claim_lost"
        with database.session() as session:
            row = session.get(OutboxRow, str(event_id))
            assert row.processing_owner == next_owner
            assert row.processing_attempts == 2
            assert row.processed_at is None
            assert row.processing_error_code is None
            assert session.query(CommandOutcomeRow).count() == 0
    finally:
        database.engine.dispose()


def test_legacy_active_claim_without_recorded_expiry_is_not_guessed(tmp_path):
    database, event_id, message = setup_event(tmp_path)
    called = []
    try:
        with database.session() as session:
            row = session.get(OutboxRow, str(event_id))
            row.processing_owner = "unknown-legacy-worker"
            row.processing_started_at = NOW
            row.processing_attempts = 1
        future = NOW + timedelta(days=1)
        report = OutboxDispatcher(
            database, FakePublisher(), clock=lambda: future
        ).recover_unprocessed_once()
        result = CommandWorker(
            lambda command: called.append(command.event_key),
            database=database,
            clock=lambda: future,
        ).handle(message)
        assert report.claimed == 0
        assert result.reason == "in_progress"
        assert called == []
    finally:
        database.engine.dispose()


@pytest.mark.parametrize("method", ["mark_published", "mark_failed", "mark_republish_failed"])
def test_stale_publisher_attempt_cannot_clear_reused_dispatcher_owner(tmp_path, method):
    database, event_id, _ = setup_event(tmp_path)
    try:
        with database.session() as session:
            OutboxRepository(session).claim_unprocessed(
                owner_id="shared-dispatcher",
                now=NOW + timedelta(seconds=61),
                lease_seconds=10,
            )
        with database.session() as stale_session:
            old = stale_session.get(OutboxRow, str(event_id))
            assert old.dispatch_attempts == 2
            with database.session() as other:
                claim = OutboxRepository(other).claim_unprocessed(
                    owner_id="shared-dispatcher",
                    now=NOW + timedelta(seconds=72),
                    lease_seconds=10,
                )
                assert claim[0].dispatch_attempts == 3
            kwargs = {
                "owner_id": "shared-dispatcher",
                "dispatch_attempt": 2,
                "now": NOW + timedelta(seconds=72),
            }
            if method != "mark_published":
                kwargs.update(
                    error_code="old-error", error_message="stale publisher", retry_delay_seconds=1
                )
            with pytest.raises(OutboxClaimError, match="attempt has been replaced"):
                getattr(OutboxRepository(stale_session), method)(event_id, **kwargs)
        with database.session() as session:
            current = session.get(OutboxRow, str(event_id))
            assert current.claimed_by == "shared-dispatcher"
            assert current.dispatch_attempts == 3
            assert current.last_error_code is None
    finally:
        database.engine.dispose()
