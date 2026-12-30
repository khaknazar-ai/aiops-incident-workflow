"""Original synthetic compositions; source rationale is in FAILURE_SCENARIOS.md."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from agentops.api.main import create_app
from agentops.persistence import CommandOutcomeRow, Database, OutboxRow
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.worker.dispatch import (
    DispatchMessage,
    FakePublisher,
    OutboxDispatcher,
    PublisherError,
)
from agentops.worker.runtime import DurableRuntimeFactory
from agentops.worker.tasks import CommandWorker, RuntimeCommandExecutor

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def durable_queue(tmp_path):
    url = f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}"
    database = Database(url)
    database.create_schema()
    with database.session() as session:
        for index in range(2):
            session.add(
                OutboxRow(
                    id=str(uuid4()),
                    event_key=f"synthetic-command-{index}",
                    event_type="synthetic.execute",
                    aggregate_type="synthetic",
                    aggregate_id=str(uuid4()),
                    payload_json={"operation": index},
                    created_at=NOW + timedelta(seconds=index),
                )
            )
    try:
        yield database, url
    finally:
        database.engine.dispose()


def test_accepted_publish_timeout_then_restart_does_not_repeat_execution(durable_queue):
    database, url = durable_queue
    delivered: list[DispatchMessage] = []

    class LostAcknowledgement:
        def publish(self, message):
            delivered.append(message)
            raise PublisherError("synthetic response lost after broker acceptance")

    report = OutboxDispatcher(
        database, LostAcknowledgement(), clock=lambda: NOW, base_retry_delay_seconds=0
    ).dispatch_once()
    assert report.failed == 2 and report.published == 0
    replacement = FakePublisher()
    recovered = OutboxDispatcher(
        database, replacement, clock=lambda: NOW + timedelta(seconds=2)
    ).dispatch_once()
    assert recovered.published == 2
    assert {m.event_key for m in delivered} == {m.event_key for m in replacement.messages}
    effects = []
    worker = CommandWorker(
        lambda m: effects.append(m.event_key), database=database, clock=lambda: NOW
    )
    assert all(worker.handle(message).processed for message in delivered)
    database.engine.dispose()
    reopened = Database(url)
    try:
        restarted = CommandWorker(
            lambda m: effects.append(m.event_key), database=reopened, clock=lambda: NOW
        )
        assert [restarted.handle(m).reason for m in replacement.messages] == [
            "duplicate",
            "duplicate",
        ]
        assert len(effects) == len(set(effects)) == 2
        with reopened.session() as session:
            assert session.query(CommandOutcomeRow).count() == 2
            assert all(r.processing_attempts == 1 for r in session.query(OutboxRow).all())
    finally:
        reopened.engine.dispose()


def test_partial_publish_outage_preserves_healthy_progress_and_retry_deadline(durable_queue):
    database, _ = durable_queue
    first_publisher = FakePublisher(fail_event_keys={"synthetic-command-0"})
    first = OutboxDispatcher(
        database,
        first_publisher,
        clock=lambda: NOW,
        base_retry_delay_seconds=10,
        max_attempts=3,
    ).dispatch_once()
    assert (first.published, first.failed) == (1, 1)
    effects = []
    worker = CommandWorker(lambda m: effects.append(m.event_key), database=database)
    assert worker.handle(first_publisher.messages[0]).processed
    recovery_publisher = FakePublisher()
    dispatcher = OutboxDispatcher(
        database, recovery_publisher, clock=lambda: NOW + timedelta(seconds=9)
    )
    assert dispatcher.dispatch_once().claimed == 0
    dispatcher.clock = lambda: NOW + timedelta(seconds=10)
    assert dispatcher.dispatch_once().published == 1
    recovered = recovery_publisher.messages[0]
    assert recovered.event_key == "synthetic-command-0"
    assert worker.handle(recovered).processed
    assert worker.handle(first_publisher.messages[0]).reason == "duplicate"
    assert dispatcher.dispatch_once().claimed == 0
    assert sorted(effects) == ["synthetic-command-0", "synthetic-command-1"]
    with database.session() as session:
        assert session.query(CommandOutcomeRow).count() == 2
        attempts = {r.event_key: r.dispatch_attempts for r in session.query(OutboxRow).all()}
        assert attempts == {"synthetic-command-0": 2, "synthetic-command-1": 1}


def test_delayed_approval_delivery_after_cancel_and_restart_cannot_mutate(tmp_path):
    url = f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}"
    database = Database(url)
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    environment_id = simulator.environment_identity.environment_id
    checkpoint = tmp_path / "checkpoints.sqlite"
    headers = {"X-API-Key": "synthetic-admin-key"}
    context = simulator.incident_context()
    publisher = FakePublisher()
    dispatcher = OutboxDispatcher(database, publisher)
    worker = CommandWorker(
        RuntimeCommandExecutor(DurableRuntimeFactory(database, checkpoint_path=checkpoint)),
        database=database,
    )
    try:
        with TestClient(
            create_app(
                database,
                api_keys={"synthetic-admin-key": {"actor_id": "synthetic-admin", "role": "admin"}},
                auto_create_schema=False,
            )
        ) as client:
            incident = client.post(
                "/api/v1/incidents",
                headers=headers,
                json={k: context[k] for k in ("title", "description", "service_name")}
                | {"severity": "SEV2"},
            )
            assert incident.status_code == 201
            run = client.post(
                f"/api/v1/incidents/{incident.json()['id']}/runs",
                headers=headers,
                json={"environment_id": str(environment_id), "scenario": "bad-deployment"},
            )
            assert run.status_code == 202
            run_id = run.json()["id"]
            assert dispatcher.dispatch_once().published == 2
            assert all(worker.handle(m).processed for m in publisher.messages)
            approval_id = client.get("/api/v1/approvals", headers=headers).json()[0]["id"]
            decision_path = f"/api/v1/approvals/{approval_id}/approve"
            decision = {"reason": "synthetic decision before delivery interruption"}
            assert client.post(decision_path, headers=headers, json=decision).status_code == 200
            offset = len(publisher.messages)
            assert dispatcher.dispatch_once().published == 2
            delayed = publisher.messages[offset:]
            assert client.post(f"/api/v1/runs/{run_id}/cancel", headers=headers).status_code == 202
        database.engine.dispose()
        # Recreate API/runtime/worker objects against the same isolated durable stores.
        restarted_database = Database(url)
        try:
            restarted = CommandWorker(
                RuntimeCommandExecutor(
                    DurableRuntimeFactory(restarted_database, checkpoint_path=checkpoint)
                ),
                database=restarted_database,
            )
            for message in reversed(delayed):
                assert restarted.handle(message).processed
                assert restarted.handle(message).reason == "duplicate"
            with TestClient(
                create_app(
                    restarted_database,
                    api_keys={
                        "synthetic-admin-key": {"actor_id": "synthetic-admin", "role": "admin"}
                    },
                    auto_create_schema=False,
                )
            ) as client:
                assert (
                    client.get(f"/api/v1/runs/{run_id}", headers=headers).json()["status"]
                    == "CANCELLED"
                )
                # Historical replay is allowed; changing that decision is a conflict.
                assert client.post(decision_path, headers=headers, json=decision).status_code == 200
                assert (
                    client.post(
                        f"/api/v1/approvals/{approval_id}/reject", headers=headers, json={}
                    ).status_code
                    == 409
                )
            persisted = PersistentSimulator(restarted_database, environment_id)
            assert persisted.get_service_status("payment-service")["version"] == "v1.8.4"
            assert persisted.mutation_history() == ()
            with restarted_database.session() as session:
                for message in delayed:
                    rows = session.query(CommandOutcomeRow).filter_by(
                        event_id=str(message.event_id)
                    )
                    assert rows.count() == 1
        finally:
            restarted_database.engine.dispose()
    finally:
        database.engine.dispose()
