"""Scoped R07 review: connection loss between lease admission and saver write."""

from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta
from uuid import UUID, uuid4

import psycopg
import pytest
import test_postgres_checkpoints as shared
from fastapi.testclient import TestClient
from psycopg.pq import TransactionStatus
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from agentops.checkpoint import CheckpointCompatibilityError
from agentops.checkpoint_postgres import migrate_postgres_checkpoints
from agentops.domain import utc_now
from agentops.persistence import RunLeaseRepository
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role
from agentops.worker.dispatch import FakePublisher, OutboxDispatcher

pg_database = shared.pg_database
_runtime = shared._runtime
_CONNECTION_FAILURES = (psycopg.Error, SQLAlchemyError, CheckpointCompatibilityError)


def _counts(connection):
    return tuple(
        connection.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]
        for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
    )


@pytest.mark.parametrize("operation", ["put", "put_writes", "delete_thread"])
def test_lost_lease_connection_cannot_commit_after_takeover(pg_database, operation):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    now = utc_now()
    runtime = _runtime(database, simulator, lease_clock=lambda: now)
    try:
        runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        runtime._acquire_lease()
        store = runtime._checkpoint_store
        latest = store.saver.get_tuple(runtime.last_config)
        before = _counts(store.connection)
        renew = runtime._renew_lease
        replacement_generations = []

        def lose_connection_then_take_over(session=None):
            renew(session)
            assert session is not None
            pid = session.execute(text("SELECT pg_backend_pid()")).scalar_one()
            # Terminate only the admitted write's connection in our fresh test DB.
            assert store.connection.execute(
                "SELECT pg_terminate_backend(%s) AS stopped", (pid,)
            ).fetchone()["stopped"]
            with database.session() as replacement_session:
                replacement = RunLeaseRepository(replacement_session).acquire(
                    runtime._run.id,
                    owner_id="review-replacement",
                    now=now + timedelta(seconds=31),
                    ttl_seconds=30,
                )
                replacement_generations.append(replacement.generation)

        runtime._renew_lease = lose_connection_then_take_over
        with pytest.raises(_CONNECTION_FAILURES):
            if operation == "put":
                checkpoint = deepcopy(latest.checkpoint)
                checkpoint["id"] = str(uuid4())
                store.saver.put(latest.config, checkpoint, {}, {})
            elif operation == "put_writes":
                store.saver.put_writes(latest.config, [("review_stale", True)], "review-stale")
            else:
                store.saver.delete_thread(runtime._run.thread_id)
        assert replacement_generations == [runtime._lease_generation + 1]
        assert _counts(store.connection) == before, "stale saver changed committed checkpoints"
    finally:
        runtime.close()


@pytest.mark.parametrize("operation", ["put", "put_writes", "delete_thread"])
def test_connection_loss_after_mutation_rolls_back_and_run_resumes(pg_database, operation):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    now = utc_now()
    runtime = _runtime(database, simulator, lease_clock=lambda: now)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        runtime._acquire_lease()
        store = runtime._checkpoint_store
        latest = store.saver.get_tuple(runtime.last_config)
        before = _counts(store.connection)
        original_guard = store.saver.write_guard
        reached = []

        @contextmanager
        def lose_before_commit(config):
            with original_guard(config) as session:
                pid = session.execute(text("SELECT pg_backend_pid()")).scalar_one()
                yield session
                reached.append(True)
                assert store.connection.execute(
                    "SELECT pg_terminate_backend(%s) AS stopped", (pid,)
                ).fetchone()["stopped"]
                with database.session() as replacement_session:
                    RunLeaseRepository(replacement_session).acquire(
                        runtime._run.id,
                        owner_id="review-after-write-replacement",
                        now=now + timedelta(seconds=31),
                        ttl_seconds=30,
                    )

        store.saver.write_guard = lose_before_commit
        with pytest.raises(_CONNECTION_FAILURES):
            if operation == "put":
                checkpoint = deepcopy(latest.checkpoint)
                checkpoint["id"] = str(uuid4())
                store.saver.put(latest.config, checkpoint, {}, {})
            elif operation == "put_writes":
                store.saver.put_writes(latest.config, [("review_partial", True)], "review-partial")
            else:
                store.saver.delete_thread(runtime._run.thread_id)
        assert reached == [True]
        assert _counts(store.connection) == before
    finally:
        runtime.close()
    recovered = _runtime(database, simulator, lease_clock=lambda: now + timedelta(seconds=62))
    try:
        result = recovered.resume_approval(
            run_id=pending.run.id,
            actor=Actor(actor_id="review-approver", role=Role.APPROVER),
            approved=True,
        )
        assert result.run.status.value == "SUCCEEDED"
        assert result.run.thread_id == pending.run.thread_id
        assert len(simulator.mutation_history()) == 1
    finally:
        recovered.close()


def test_public_worker_checkpoint_sql_stays_uncommitted_until_lease_guard_exit(
    pg_database, monkeypatch
):
    from agentops.checkpoint_postgres import _TransactionalPostgresSaver
    from agentops.persistence import AgentRunRepository, ApprovalRepository, Database

    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    writer = _TransactionalPostgresSaver._writer
    observed = []

    @contextmanager
    def inspect_transaction(saver_wrapper, config):
        with writer(saver_wrapper, config) as writer_saver:
            connection = writer_saver.conn
            assert connection.info.transaction_status == TransactionStatus.INTRANS
            assert connection is not saver_wrapper.delegate.conn
            before = _counts(saver_wrapper.delegate.conn)
            yield writer_saver
            assert connection.info.transaction_status == TransactionStatus.INTRANS
            assert _counts(saver_wrapper.delegate.conn) == before
            observed.append(True)

    monkeypatch.setattr(_TransactionalPostgresSaver, "_writer", inspect_transaction)
    publisher = FakePublisher()
    with TestClient(shared._app(database)) as client:
        incident = client.post(
            "/api/v1/incidents",
            headers=shared.ADMIN,
            json={
                "title": "Transaction boundary fixture",
                "description": "Synthetic",
                "service_name": "payment-service",
                "severity": "SEV2",
            },
        )
        assert incident.status_code == 201
        created = client.post(
            f"/api/v1/incidents/{incident.json()['id']}/runs",
            headers=shared.ADMIN,
            json={
                "environment_id": str(simulator.environment_identity.environment_id),
                "scenario": "bad-deployment",
            },
        )
        assert created.status_code == 202
        run_id, thread_id = UUID(created.json()["id"]), created.json()["thread_id"]
        OutboxDispatcher(database, publisher).dispatch_once()
        worker = shared._worker(database, [])
        assert publisher.messages and all(worker.handle(m).processed for m in publisher.messages)
        with database.session() as session:
            assert (
                AgentRunRepository(session).require(run_id).status.value == "WAITING_FOR_APPROVAL"
            )
            approval_id = ApprovalRepository(session).get_for_run(run_id).id
    database.engine.dispose()
    reopened = Database(database.engine.url.render_as_string(hide_password=False))
    resumed = FakePublisher()
    try:
        with TestClient(shared._app(reopened)) as client:
            assert (
                client.post(
                    f"/api/v1/approvals/{approval_id}/approve",
                    headers=shared.ADMIN,
                    json={"reason": "Review transaction acceptance"},
                ).status_code
                == 200
            )
            OutboxDispatcher(reopened, resumed).dispatch_once()
            worker = shared._worker(reopened, [])
            assert resumed.messages and all(worker.handle(m).processed for m in resumed.messages)
            final = client.get(f"/api/v1/runs/{run_id}", headers=shared.ADMIN)
            assert final.json()["status"] == "SUCCEEDED"
            assert final.json()["thread_id"] == thread_id
            assert all(worker.handle(m).reason == "duplicate" for m in resumed.messages)
        persisted = PersistentSimulator(reopened, simulator.environment_identity.environment_id)
        assert len(persisted.mutation_history()) == 1
        assert observed and len(observed) > 10
    finally:
        reopened.engine.dispose()


def test_postgres_runtime_rejects_raw_saver_override(pg_database):
    from langgraph.checkpoint.memory import InMemorySaver

    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = _runtime(database, simulator)
    try:
        for saver in (runtime._checkpoint_store.saver.delegate, InMemorySaver()):
            with pytest.raises(CheckpointCompatibilityError, match="cannot be overridden"):
                runtime.compile(checkpointer=saver)
    finally:
        runtime.close()
