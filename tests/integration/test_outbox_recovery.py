from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from agentops.persistence import (
    CommandOutcomeRow,
    CommandOutcomeStatus,
    Database,
    OutboxClaimError,
    OutboxRepository,
    OutboxRow,
)
from agentops.worker.dispatch import (
    DispatchMessage,
    DispatchMessageError,
    FakePublisher,
    OutboxDispatcher,
    PublisherError,
)
from agentops.worker.tasks import (
    CommandWorker,
    RuntimeCommandError,
    RuntimeCommandExecutor,
    RuntimeCommandHandler,
)

NOW = datetime(2026, 9, 13, tzinfo=UTC)


def _database_with_events(count: int = 1) -> tuple[Database, list[UUID]]:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    event_ids: list[UUID] = []
    with database.session() as session:
        for index in range(count):
            event_id = uuid4()
            event_ids.append(event_id)
            session.add(
                OutboxRow(
                    id=str(event_id),
                    event_key=f"event-{index}",
                    event_type="run.created",
                    aggregate_type="agent_run",
                    aggregate_id=str(uuid4()),
                    payload_json={"index": index},
                    created_at=NOW + timedelta(seconds=index),
                )
            )
    return database, event_ids


def test_dispatch_claims_and_publishes_each_event_once() -> None:
    database, _ = _database_with_events(2)
    publisher = FakePublisher()
    dispatcher = OutboxDispatcher(database, publisher, owner_id="dispatcher-a", clock=lambda: NOW)

    first = dispatcher.dispatch_once()
    second = dispatcher.dispatch_once()

    assert first.claimed == 2
    assert first.published == 2
    assert second.claimed == 0
    assert len(publisher.messages) == 2
    with database.session() as session:
        rows = session.query(OutboxRow).all()
        assert all(row.published_at is not None for row in rows)
        assert all(row.dispatch_attempts == 1 for row in rows)


def test_expired_claim_is_recoverable_by_another_dispatcher() -> None:
    database, event_ids = _database_with_events()
    with database.session() as session:
        claims = OutboxRepository(session).claim_due(
            owner_id="dead-dispatcher",
            now=NOW,
            lease_seconds=10,
            limit=1,
        )
        assert claims[0].event_id == event_ids[0]

    publisher = FakePublisher()
    recovered = OutboxDispatcher(
        database,
        publisher,
        owner_id="recovery-dispatcher",
        lease_seconds=10,
        clock=lambda: NOW + timedelta(seconds=11),
    ).dispatch_once()

    assert recovered.claimed == 1
    assert recovered.published == 1
    assert len(publisher.messages) == 1
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        assert row.dispatch_attempts == 2


def test_publish_failure_uses_bounded_retry_and_exhausts() -> None:
    database, _ = _database_with_events()
    publisher = FakePublisher(fail_event_keys={"event-0"})
    dispatcher = OutboxDispatcher(
        database,
        publisher,
        owner_id="dispatcher-a",
        max_attempts=2,
        base_retry_delay_seconds=0,
        clock=lambda: NOW,
    )

    first = dispatcher.dispatch_once()
    second = dispatcher.dispatch_once()
    third = dispatcher.dispatch_once()

    assert first.failed == 1 and first.exhausted == 0
    assert second.failed == 0 and second.exhausted == 1
    assert third.claimed == 0
    with database.session() as session:
        row = session.query(OutboxRow).one()
        assert row.dispatch_attempts == 2
        assert row.last_error_code == "RetryExhausted"
        assert row.published_at is None


def test_dispatcher_survives_stale_claim_during_failure_ack() -> None:
    database, event_ids = _database_with_events()

    class StealingPublisher:
        def publish(self, _message: DispatchMessage) -> None:
            with database.session() as session:
                stolen = OutboxRepository(session).claim_due(
                    owner_id="other-dispatcher",
                    now=NOW + timedelta(seconds=11),
                    lease_seconds=10,
                    limit=1,
                )
                assert stolen
            raise PublisherError("broker unavailable")

    report = OutboxDispatcher(
        database,
        StealingPublisher(),
        owner_id="dispatcher-a",
        lease_seconds=10,
        clock=lambda: NOW,
    ).dispatch_once()

    assert report.claimed == 1
    assert report.published == 0
    assert report.failed == 1
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        assert row.published_at is None
        assert row.claimed_by == "other-dispatcher"


def test_publish_requires_current_claim_owner() -> None:
    database, event_ids = _database_with_events()
    with database.session() as session:
        OutboxRepository(session).claim_due(owner_id="dispatcher-a", now=NOW)
    with database.session() as session:
        with pytest.raises(OutboxClaimError):
            OutboxRepository(session).mark_published(
                event_ids[0], owner_id="dispatcher-b", dispatch_attempt=1, now=NOW
            )


def test_worker_deduplicates_logical_event_key() -> None:
    calls: list[str] = []

    def execute(message: DispatchMessage) -> None:
        calls.append(message.event_key)

    message = DispatchMessage(
        event_id=uuid4(),
        event_key="run:one:created",
        event_type="run.created",
        aggregate_type="agent_run",
        aggregate_id="run-one",
        payload={"run_id": "run-one"},
        attempt=1,
    )
    worker = CommandWorker(execute)

    first = worker.handle(message)
    duplicate = worker.handle(message)

    assert first.processed is True
    assert duplicate.processed is False
    assert duplicate.reason == "duplicate"
    assert calls == ["run:one:created"]


def _message_for(database: Database, event_id: UUID, event_key: str = "event-0") -> DispatchMessage:
    with database.session() as session:
        row = session.get(OutboxRow, str(event_id))
        assert row is not None
        return DispatchMessage(
            event_id=event_id,
            event_key=event_key,
            event_type=row.event_type,
            aggregate_type=row.aggregate_type,
            aggregate_id=row.aggregate_id,
            payload=row.payload_json,
            attempt=1,
        )


def test_recovery_scan_republishes_published_unprocessed_command() -> None:
    database, event_ids = _database_with_events()
    first_publisher = FakePublisher()
    first = OutboxDispatcher(
        database,
        first_publisher,
        owner_id="dispatcher-a",
        clock=lambda: NOW,
    ).dispatch_once()
    assert first.published == 1

    recovery_publisher = FakePublisher()
    immediate = OutboxDispatcher(
        database,
        recovery_publisher,
        owner_id="dispatcher-b",
        max_attempts=3,
        clock=lambda: NOW,
    ).recover_unprocessed_once()
    recovery = OutboxDispatcher(
        database,
        recovery_publisher,
        owner_id="dispatcher-b",
        max_attempts=3,
        clock=lambda: NOW + timedelta(seconds=61),
    ).recover_unprocessed_once()
    too_soon = OutboxDispatcher(
        database,
        recovery_publisher,
        owner_id="dispatcher-b",
        max_attempts=3,
        clock=lambda: NOW + timedelta(seconds=61),
    ).recover_unprocessed_once()
    final = OutboxDispatcher(
        database,
        recovery_publisher,
        owner_id="dispatcher-b",
        max_attempts=3,
        clock=lambda: NOW + timedelta(seconds=122),
    ).recover_unprocessed_once()

    assert immediate.claimed == 0
    assert recovery.claimed == 1
    assert recovery.published == 1
    assert too_soon.claimed == 0
    assert final.claimed == 1
    assert len(recovery_publisher.messages) == 1
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        assert row.published_at is not None
        assert row.processed_at is None
        assert row.dispatch_attempts == 3
        assert row.claimed_by is None


def test_recovery_scan_does_not_republish_a_live_processing_claim() -> None:
    database, event_ids = _database_with_events()
    OutboxDispatcher(
        database,
        FakePublisher(),
        owner_id="dispatcher-a",
        clock=lambda: NOW,
    ).dispatch_once()
    with database.session() as session:
        claimed = OutboxRepository(session).claim_command(
            event_ids[0],
            event_key="event-0",
            owner_id="worker-a",
            now=NOW + timedelta(seconds=61),
            lease_seconds=60,
        )
        assert claimed.state.value == "CLAIMED"

    live = OutboxDispatcher(
        database,
        FakePublisher(),
        owner_id="dispatcher-b",
        recovery_delay_seconds=60,
        clock=lambda: NOW + timedelta(seconds=61),
    ).recover_unprocessed_once()
    stale = OutboxDispatcher(
        database,
        FakePublisher(),
        owner_id="dispatcher-b",
        recovery_delay_seconds=60,
        clock=lambda: NOW + timedelta(seconds=122),
    ).recover_unprocessed_once()

    assert live.claimed == 0
    assert stale.claimed == 1


def test_recovery_scan_bounds_republish_failures() -> None:
    database, event_ids = _database_with_events()
    OutboxDispatcher(
        database,
        FakePublisher(),
        owner_id="dispatcher-a",
        clock=lambda: NOW,
    ).dispatch_once()
    failing = FakePublisher(fail_event_keys={"event-0"})
    dispatcher = OutboxDispatcher(
        database,
        failing,
        owner_id="dispatcher-b",
        max_attempts=3,
        base_retry_delay_seconds=0,
        clock=lambda: NOW + timedelta(seconds=61),
    )

    first = dispatcher.recover_unprocessed_once()
    second = dispatcher.recover_unprocessed_once()
    third = dispatcher.recover_unprocessed_once()

    assert first.failed == 1
    assert second.failed == 0 and second.exhausted == 1
    assert third.claimed == 0
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        assert row.published_at is not None
        assert row.last_error_code == "RetryExhausted"
        assert row.dispatch_attempts == 3


def test_durable_worker_deduplicates_across_worker_instances() -> None:
    database, event_ids = _database_with_events()
    calls: list[str] = []
    message = _message_for(database, event_ids[0])

    def execute(value: DispatchMessage) -> None:
        calls.append(value.event_key)

    first = CommandWorker(
        execute,
        database=database,
        owner_id="worker-a",
        clock=lambda: NOW,
    ).handle(message)
    duplicate = CommandWorker(
        execute,
        database=database,
        owner_id="worker-b",
        clock=lambda: NOW,
    ).handle(message)

    assert first.processed is True
    assert first.attempt == 1
    assert duplicate.processed is False
    assert duplicate.reason == "duplicate"
    assert calls == ["event-0"]
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        assert row.processed_at is not None
        assert row.processing_attempts == 1
        outcome = session.query(CommandOutcomeRow).one()
        assert outcome.event_id == str(event_ids[0])
        assert outcome.status == CommandOutcomeStatus.SUCCEEDED.value
        assert outcome.attempt == 1


def test_cancel_command_survives_worker_restart_without_duplicate_outcome() -> None:
    database, event_ids = _database_with_events()
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        row.event_type = "run.cancel_requested"
        row.payload_json = {"reason": "operator_requested"}
    message = _message_for(database, event_ids[0])
    calls: list[str] = []

    first = CommandWorker(
        lambda value: calls.append(value.event_type) or "cancelled",
        database=database,
        owner_id="cancel-worker-before-restart",
        clock=lambda: NOW,
    ).handle(message)
    second = CommandWorker(
        lambda value: calls.append(value.event_type) or "cancelled",
        database=database,
        owner_id="cancel-worker-after-restart",
        clock=lambda: NOW + timedelta(seconds=1),
    ).handle(message)

    assert first.processed is True
    assert second.processed is False
    assert second.reason == "duplicate"
    assert calls == ["run.cancel_requested"]
    with database.session() as session:
        outcome = session.query(CommandOutcomeRow).one()
        assert outcome.event_type == "run.cancel_requested"
        assert outcome.status == CommandOutcomeStatus.SUCCEEDED.value
        assert outcome.attempt == 1
        assert outcome.result_json == {"value": "cancelled"}
        assert session.query(CommandOutcomeRow).count() == 1


def test_command_outcome_projection_rejects_terminal_conflict() -> None:
    from agentops.persistence import CommandOutcomeConflictError, CommandOutcomeRepository

    database, event_ids = _database_with_events()
    message = _message_for(database, event_ids[0])
    worker = CommandWorker(
        lambda _value: {"accepted": True},
        database=database,
        owner_id="worker-a",
        clock=lambda: NOW,
    )
    assert worker.handle(message).processed is True

    with database.session() as session:
        outcome = session.query(CommandOutcomeRow).one()
        assert outcome.status == CommandOutcomeStatus.SUCCEEDED.value
        with pytest.raises(CommandOutcomeConflictError):
            CommandOutcomeRepository(session).record_success(
                event_id=message.event_id,
                event_key=message.event_key,
                event_type=message.event_type,
                aggregate_type=message.aggregate_type,
                aggregate_id=message.aggregate_id,
                run_id=None,
                attempt=1,
                result={"accepted": False},
                now=NOW,
            )
        assert session.query(CommandOutcomeRow).count() == 1


def test_durable_worker_uses_canonical_outbox_payload() -> None:
    database, event_ids = _database_with_events()
    stored = _message_for(database, event_ids[0])
    tampered = DispatchMessage(
        event_id=stored.event_id,
        event_key=stored.event_key,
        event_type=stored.event_type,
        aggregate_type=stored.aggregate_type,
        aggregate_id=stored.aggregate_id,
        payload={"tampered": True},
        attempt=stored.attempt,
    )
    payloads: list[dict[str, object]] = []
    worker = CommandWorker(
        lambda value: payloads.append(value.payload),
        database=database,
        owner_id="worker-a",
        clock=lambda: NOW,
    )

    result = worker.handle(tampered)

    assert result.processed is True
    assert payloads == [{"index": 0}]


def test_durable_worker_retries_executor_failure_with_bounded_attempts() -> None:
    database, event_ids = _database_with_events()
    message = _message_for(database, event_ids[0])
    attempts = 0

    def execute(_message: DispatchMessage) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient executor failure")

    worker = CommandWorker(
        execute,
        database=database,
        owner_id="worker-a",
        max_attempts=2,
        base_retry_delay_seconds=0,
        clock=lambda: NOW,
    )
    first = worker.handle(message)
    second = worker.handle(message)
    duplicate = worker.handle(message)

    assert first.processed is False
    assert first.reason == "retry"
    assert second.processed is True
    assert duplicate.reason == "duplicate"
    assert attempts == 2
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        assert row.processing_attempts == 2
        assert row.processed_at is not None
        assert row.processing_error_code is None
        outcome = session.query(CommandOutcomeRow).one()
        assert outcome.status == CommandOutcomeStatus.SUCCEEDED.value
        assert outcome.attempt == 2
        assert outcome.error_code is None


def test_durable_worker_marks_processing_retry_exhausted() -> None:
    database, event_ids = _database_with_events()
    message = _message_for(database, event_ids[0])

    def execute(_message: DispatchMessage) -> None:
        raise RuntimeError("permanent executor failure")

    worker = CommandWorker(
        execute,
        database=database,
        owner_id="worker-a",
        max_attempts=2,
        base_retry_delay_seconds=0,
        clock=lambda: NOW,
    )
    first = worker.handle(message)
    second = worker.handle(message)
    third = worker.handle(message)

    assert first.reason == "retry"
    assert second.reason == "processing_retry_exhausted"
    assert second.error_code == "ProcessingRetryExhausted"
    assert third.reason == "processing_retry_exhausted"
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        assert row.processing_attempts == 2
        assert row.processing_error_code == "ProcessingRetryExhausted"
        assert row.processed_at is None
        outcome = session.query(CommandOutcomeRow).one()
        assert outcome.status == CommandOutcomeStatus.EXHAUSTED.value
        assert outcome.attempt == 2
        assert outcome.error_code == "ProcessingRetryExhausted"


def test_durable_worker_recovers_expired_processing_claim() -> None:
    database, event_ids = _database_with_events()
    message = _message_for(database, event_ids[0])
    with database.session() as session:
        result = OutboxRepository(session).claim_command(
            event_ids[0],
            event_key="event-0",
            owner_id="dead-worker",
            now=NOW,
            lease_seconds=10,
        )
        assert result.state.value == "CLAIMED"

    calls: list[str] = []
    worker = CommandWorker(
        lambda value: calls.append(value.event_key),
        database=database,
        owner_id="recovery-worker",
        lease_seconds=10,
        clock=lambda: NOW + timedelta(seconds=11),
    )
    recovered = worker.handle(message)

    assert recovered.processed is True
    assert calls == ["event-0"]
    with database.session() as session:
        row = session.get(OutboxRow, str(event_ids[0]))
        assert row is not None
        assert row.processing_attempts == 2


def test_dispatch_message_decoder_rejects_malformed_payload() -> None:
    with pytest.raises(DispatchMessageError):
        DispatchMessage.from_payload({"event_id": "not-a-uuid"})


def test_celery_task_registration_uses_command_worker_without_eager_mode() -> None:
    from agentops.worker.celery_app import create_celery_app
    from agentops.worker.tasks import register_celery_task

    database, event_ids = _database_with_events()
    message = _message_for(database, event_ids[0])
    calls: list[str] = []
    app = create_celery_app(broker_url="redis://localhost:6379/15")
    task = register_celery_task(
        app,
        lambda: CommandWorker(lambda value: calls.append(value.event_key)),
    )

    result = task.run(message.as_payload())

    assert result["processed"] is True
    assert result["event_key"] == "event-0"
    assert calls == ["event-0"]
    with pytest.raises(DispatchMessageError):
        task.run({})


class _RecordingRuntime(RuntimeCommandHandler):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def start(self, message: DispatchMessage) -> str:
        run_id = str(message.payload["run_id"])
        self.calls.append(("start", run_id))
        return "started"

    def resume_approval(self, message: DispatchMessage) -> str:
        run_id = str(message.payload["run_id"])
        self.calls.append(("resume_approval", run_id))
        return "resumed"

    def cancel(self, message: DispatchMessage) -> str:
        run_id = str(message.payload["run_id"])
        self.calls.append(("cancel", run_id))
        return "cancelled"


def _runtime_message(event_type: str, payload: dict[str, object] | None = None) -> DispatchMessage:
    return DispatchMessage(
        event_id=uuid4(),
        event_key=f"{event_type}:run-1",
        event_type=event_type,
        aggregate_type="agent_run",
        aggregate_id="run-1",
        payload=payload if payload is not None else {"run_id": "run-1"},
        attempt=1,
    )


def test_runtime_command_executor_routes_supported_commands() -> None:
    runtime = _RecordingRuntime()
    factory_calls: list[str] = []

    def factory(message: DispatchMessage) -> RuntimeCommandHandler:
        factory_calls.append(str(message.payload["run_id"]))
        return runtime

    executor = RuntimeCommandExecutor(factory)

    assert executor(_runtime_message("run.created")) == "started"
    assert executor(_runtime_message("approval.decided")) == "resumed"
    assert executor(_runtime_message("run.approval_wakeup")) == "resumed"
    assert executor(_runtime_message("run.cancel_requested")) == "cancelled"
    assert runtime.calls == [
        ("start", "run-1"),
        ("resume_approval", "run-1"),
        ("resume_approval", "run-1"),
        ("cancel", "run-1"),
    ]
    assert factory_calls == ["run-1", "run-1", "run-1", "run-1"]


@pytest.mark.parametrize("payload", [{}, {"run_id": ""}, {"run_id": 42}])
def test_runtime_command_executor_requires_non_empty_run_id(
    payload: dict[str, object],
) -> None:
    executor = RuntimeCommandExecutor(lambda _message: _RecordingRuntime())

    with pytest.raises(RuntimeCommandError, match="run_id"):
        executor(_runtime_message("run.created", payload))


def test_runtime_command_executor_rejects_unknown_event_type() -> None:
    factory_calls: list[str] = []

    def factory(_message: DispatchMessage) -> RuntimeCommandHandler:
        factory_calls.append("created")
        return _RecordingRuntime()

    executor = RuntimeCommandExecutor(factory)

    with pytest.raises(RuntimeCommandError, match="unsupported command event type"):
        executor(_runtime_message("incident.created"))
    assert factory_calls == []
