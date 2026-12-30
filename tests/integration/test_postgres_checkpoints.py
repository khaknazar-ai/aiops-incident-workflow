"""New backend-specific cases; every PostgreSQL database is a fresh owned fixture."""

import os
from copy import deepcopy
from datetime import timedelta
from uuid import UUID, uuid4

import psycopg
import pytest
from alembic.command import check, upgrade
from alembic.config import Config
from fastapi.testclient import TestClient
from psycopg import sql
from sqlalchemy.engine import make_url

from agentops.api.main import create_app
from agentops.checkpoint import CheckpointCompatibilityError
from agentops.checkpoint_postgres import (
    PostgresCheckpointStore,
    migrate_postgres_checkpoints,
)
from agentops.domain import AgentRunStatus, utc_now
from agentops.llm import FakeLLMClient, ModelConfig
from agentops.persistence import (
    AgentRunRepository,
    ApprovalRepository,
    CheckpointRepository,
    Database,
    HypothesisLineageRepository,
    RunBudgetRepository,
    RunLeaseFencedError,
    RunLeaseRepository,
    SimulationReceiptRow,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolGateway
from agentops.worker.dispatch import FakePublisher, OutboxDispatcher
from agentops.worker.runtime import DurableRuntimeFactory
from agentops.worker.tasks import CommandWorker, RuntimeCommandExecutor
from agentops.workflows.incident_triage import IncidentTriageRuntime

ADMIN = {"X-API-Key": "r07-fictional-admin"}
APPROVER = Actor(actor_id="r07-reviewer", role=Role.APPROVER)


@pytest.fixture
def pg_database():
    owner_url = os.getenv("AGENTOPS_TEST_POSTGRES_URL")
    if not owner_url:
        pytest.skip("requires an explicitly supplied disposable PostgreSQL owner database")
    owner = make_url(owner_url)
    # Refuse credentials for a general-purpose database. CREATE only, no drops.
    if owner.database != "aiops_r07_owner" or owner.host != "127.0.0.1":
        pytest.fail("R07 fixtures require their dedicated localhost owner database")
    name = f"r07_{uuid4().hex}"
    with psycopg.connect(
        owner.set(drivername="postgresql").render_as_string(hide_password=False),
        autocommit=True,
        connect_timeout=5,
    ) as connection:
        connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    url = owner.set(database=name)
    config = Config("alembic.ini")
    config.set_main_option(
        "sqlalchemy.url", url.render_as_string(hide_password=False).replace("%", "%%")
    )
    upgrade(config, "head")
    database = Database(url.render_as_string(hide_password=False))
    try:
        yield database, config
    finally:
        database.engine.dispose()


def _runtime(database, simulator, **kwargs):
    return IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_backend="postgres",
        auto_create_schema=False,
        **kwargs,
    )


def _app(database):
    return create_app(
        database,
        api_keys={"r07-fictional-admin": {"actor_id": "r07-reviewer", "role": "admin"}},
        auto_create_schema=False,
    )


def _worker(database, clients):
    def provider():
        client = FakeLLMClient()
        clients.append(client)
        return client

    return CommandWorker(
        RuntimeCommandExecutor(
            DurableRuntimeFactory(database, checkpoint_backend="postgres", llm_factory=provider)
        ),
        database=database,
        base_retry_delay_seconds=0,
    )


def test_postgres_api_worker_recreation_preserves_identity_lineage_and_one_effect(pg_database):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    clients = []
    publisher = FakePublisher()
    with TestClient(_app(database)) as client:
        incident = client.post(
            "/api/v1/incidents",
            headers=ADMIN,
            json={
                "title": "R07 fixture",
                "description": "Synthetic",
                "service_name": "payment-service",
                "severity": "SEV2",
            },
        )
        assert incident.status_code == 201
        response = client.post(
            f"/api/v1/incidents/{incident.json()['id']}/runs",
            headers=ADMIN,
            json={
                "environment_id": str(simulator.environment_identity.environment_id),
                "scenario": "bad-deployment",
            },
        )
        assert response.status_code == 202
        run_id, thread_id = UUID(response.json()["id"]), response.json()["thread_id"]
        OutboxDispatcher(database, publisher).dispatch_once()
        worker = _worker(database, clients)
        assert publisher.messages
        assert all(worker.handle(message).processed for message in publisher.messages)
        with database.session() as session:
            assert (
                AgentRunRepository(session).require(run_id).status
                is AgentRunStatus.WAITING_FOR_APPROVAL
            )
            approval = ApprovalRepository(session).get_for_run(run_id)
            hypotheses = HypothesisLineageRepository(session).heads(run_id)
            assert hypotheses
            budget = RunBudgetRepository(session).require(run_id)
            before = (budget.steps_used, budget.llm_calls_used, budget.tool_calls_used)
    url = database.engine.url.render_as_string(hide_password=False)
    database.engine.dispose()
    reopened = Database(url)
    new_clients, resumed = [], FakePublisher()
    try:
        with TestClient(_app(reopened)) as client:
            decision = client.post(
                f"/api/v1/approvals/{approval.id}/approve",
                headers=ADMIN,
                json={"reason": "Fictional R07 approval"},
            )
            assert decision.status_code == 200
            OutboxDispatcher(reopened, resumed).dispatch_once()
            worker = _worker(reopened, new_clients)
            assert resumed.messages
            assert all(worker.handle(message).processed for message in resumed.messages)
            final = client.get(f"/api/v1/runs/{run_id}", headers=ADMIN)
            assert final.status_code == 200 and final.json()["status"] == "SUCCEEDED"
            assert final.json()["thread_id"] == thread_id
            with reopened.session() as session:
                assert HypothesisLineageRepository(session).heads(run_id) == hypotheses
                budget = RunBudgetRepository(session).require(run_id)
                assert all(
                    a >= b
                    for a, b in zip(
                        (budget.steps_used, budget.llm_calls_used, budget.tool_calls_used),
                        before,
                        strict=True,
                    )
                )
                assert session.query(SimulationReceiptRow).count() == 1
            calls = sum(len(item.calls) for item in new_clients)
            assert all(worker.handle(message).reason == "duplicate" for message in resumed.messages)
            assert sum(len(item.calls) for item in new_clients) == calls
            # Repeating the public human decision also cannot create another effect.
            repeated = client.post(
                f"/api/v1/approvals/{approval.id}/approve",
                headers=ADMIN,
                json={"reason": "Fictional R07 approval"},
            )
            assert repeated.status_code == 200
            with reopened.session() as session:
                assert session.query(SimulationReceiptRow).count() == 1
    finally:
        reopened.engine.dispose()


def test_postgres_schema_requires_explicit_versioned_migration_and_no_domain_drift(pg_database):
    database, config = pg_database
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    with pytest.raises(CheckpointCompatibilityError, match="migrations must run"):
        _runtime(database, simulator)
    first = migrate_postgres_checkpoints(database.engine.url)
    assert migrate_postgres_checkpoints(database.engine.url) == first
    runtime = _runtime(database, simulator)
    try:
        rows = runtime._checkpoint_store.connection.execute(
            "SELECT v FROM checkpoint_migrations ORDER BY v"
        ).fetchall()
        assert [row["v"] for row in rows] == list(range(first + 1))
        check(config)
    finally:
        runtime.close()


@pytest.mark.parametrize("operation", ["put", "put_writes", "delete_thread"])
def test_postgres_stale_generation_cannot_write_checkpoint(pg_database, operation):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    now = utc_now()
    runtime = _runtime(database, simulator, lease_clock=lambda: now)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        runtime._acquire_lease()
        saver = runtime._checkpoint_store.saver
        config = deepcopy(runtime.last_config)
        latest = saver.get_tuple(config)
        config = latest.config
        before = list(saver.list(config))
        with database.session() as session:
            replacement = RunLeaseRepository(session).acquire(
                runtime._run.id,
                owner_id="r07-replacement",
                now=now + timedelta(seconds=31),
                ttl_seconds=30,
            )
            assert replacement.generation > runtime._lease_generation
        with pytest.raises(RunLeaseFencedError):
            if operation == "put":
                checkpoint = deepcopy(latest.checkpoint)
                checkpoint["id"] = str(uuid4())
                saver.put(config, checkpoint, {}, {})
            elif operation == "put_writes":
                saver.put_writes(config, [("stale", True)], "stale-task")
            else:
                saver.delete_thread(runtime._run.thread_id)
        assert list(saver.list(config)) == before
    finally:
        runtime.close()


def test_postgres_history_thread_namespace_and_runtime_version_refusal(pg_database):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = _runtime(database, simulator)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        run_id = pending.run.id
        saver = runtime._checkpoint_store.saver
        history = list(saver.list(runtime.last_config))
        assert len(history) > 1 and all(
            row.config["configurable"]["thread_id"] == pending.run.thread_id for row in history
        )
        assert saver.get_tuple({"configurable": {"thread_id": "foreign"}}) is None
        assert (
            saver.get_tuple(
                {"configurable": {"thread_id": pending.run.thread_id, "checkpoint_ns": "foreign"}}
            )
            is None
        )
        runtime._acquire_lease()
        wrong = {"configurable": {"thread_id": "foreign"}}
        with pytest.raises(CheckpointCompatibilityError, match="another run thread"):
            saver.put_writes(wrong, [("foreign", True)], "foreign-task")
        old = runtime.last_graph.get_state(runtime.last_config)
        values = deepcopy(old.values)
        values["state_schema_version"] = 999
        config = runtime.last_graph.update_state(runtime.last_config, values)
        with database.session() as session:
            row = CheckpointRepository(session).get_for_run(run_id)
            row.checkpoint_id = config["configurable"]["checkpoint_id"]
    finally:
        runtime.close()
    recreated = _runtime(database, simulator)
    try:
        with pytest.raises(CheckpointCompatibilityError):
            recreated.resume_approval(run_id=run_id, actor=APPROVER, approved=True)
        assert recreated.llm.calls == []
        with database.session() as session:
            assert session.query(SimulationReceiptRow).count() == 0
    finally:
        recreated.close()


def test_postgres_future_schema_is_refused_without_migration_or_worker_writes(pg_database):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    store = PostgresCheckpointStore(database.engine.url, write_guard=lambda _: None)
    try:
        store.connection.execute("INSERT INTO checkpoint_migrations (v) VALUES (999)")
    finally:
        store.close()
    for action in (
        migrate_postgres_checkpoints,
        lambda url: PostgresCheckpointStore(url, write_guard=lambda _: None),
    ):
        with pytest.raises(CheckpointCompatibilityError, match="version is incompatible"):
            action(database.engine.url)


@pytest.mark.parametrize(
    "backend,path",
    [
        ("invalid", None),
        ("postgres", "old.sqlite"),
        ("postgres", None),
        ("sqlite", None),
        ("memory", "old.sqlite"),
    ],
)
def test_checkpoint_backend_config_refuses_ambiguous_or_wrong_database(tmp_path, backend, path):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'untouched.sqlite').as_posix()}")
    from agentops.simulator import Simulator

    simulator = Simulator()
    try:
        with pytest.raises(CheckpointCompatibilityError):
            IncidentTriageRuntime(
                simulator,
                ToolGateway(simulator),
                database=database,
                checkpoint_backend=backend,
                checkpoint_path=path,
            )
        assert not (tmp_path / "untouched.sqlite").exists()
    finally:
        database.engine.dispose()


def test_postgres_committed_effect_recovers_after_pre_finalization_interruption(pg_database):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    first = _runtime(database, simulator)
    try:
        pending = first.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        first.close()

    def interrupt(point):
        if point == "after_graph_checkpoint":
            raise RuntimeError("R07 controlled interruption")

    interrupted = _runtime(database, simulator, fault_injector=interrupt)
    try:
        with pytest.raises(RuntimeError, match="R07 controlled interruption"):
            interrupted.resume_approval(run_id=pending.run.id, actor=APPROVER, approved=True)
        assert len(simulator.mutation_history()) == 1
    finally:
        interrupted.close()
    recovered = _runtime(database, simulator)
    try:
        final = recovered.resume_approval(run_id=pending.run.id, actor=APPROVER, approved=True)
        assert final.run.status is AgentRunStatus.SUCCEEDED
        assert final.run.thread_id == pending.run.thread_id
        assert len(simulator.mutation_history()) == 1
        assert recovered.llm.calls == []
    finally:
        recovered.close()


def test_postgres_rejection_after_recreation_has_no_effect(pg_database):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    first = _runtime(database, simulator)
    try:
        pending = first.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        first.close()
    recreated = _runtime(database, simulator)
    try:
        rejected = recreated.resume_approval(run_id=pending.run.id, actor=APPROVER, approved=False)
        assert rejected.run.status is AgentRunStatus.BLOCKED
        assert rejected.state["last_error_code"] == "ApprovalRejected"
        assert simulator.mutation_history() == ()
    finally:
        recreated.close()


def test_postgres_cli_migrates_and_environment_selects_backend(pg_database, monkeypatch, capsys):
    from agentops.checkpoint_postgres import main

    database, _ = pg_database
    monkeypatch.setenv(
        "AGENTOPS_DATABASE_URL", database.engine.url.render_as_string(hide_password=False)
    )
    monkeypatch.setenv("AGENTOPS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("AGENTOPS_CHECKPOINT_BACKEND", "postgres")
    assert main(["migrate"]) == 0
    assert "schema ready: agentops_checkpoints" in capsys.readouterr().out
    factory = DurableRuntimeFactory.from_environment(database)
    assert factory.checkpoint_backend == "postgres"
    assert factory.checkpoint_path is None


def test_postgres_connection_and_cli_errors_do_not_echo_private_configuration(monkeypatch, capsys):
    import traceback

    from agentops.checkpoint_postgres import _connect, main

    canary = "r07-private-configuration-CANARY"

    def refused(*args, **kwargs):
        raise psycopg.OperationalError(canary)

    monkeypatch.setattr(psycopg, "connect", refused)
    for url in (f"postgresql://user:{canary}@localhost/test", canary):
        with pytest.raises(CheckpointCompatibilityError) as caught:
            _connect(url)
        assert canary not in "".join(traceback.format_exception(caught.value))
    monkeypatch.setenv("AGENTOPS_DATABASE_URL", canary)
    with pytest.raises(SystemExit) as exit_info:
        main(["migrate"])
    assert exit_info.value.code == 1
    output = capsys.readouterr()
    assert canary not in output.out + output.err


def test_explicit_sqlite_and_default_memory_backend_remain_available(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.sqlite import SqliteSaver

    from agentops.simulator import Simulator

    simulator = Simulator()
    default = IncidentTriageRuntime(simulator, ToolGateway(simulator))
    sqlite = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator),
        checkpoint_backend="sqlite",
        checkpoint_path=tmp_path / "new-checkpoints.sqlite",
    )
    try:
        assert isinstance(default.compile().checkpointer, InMemorySaver)
        assert isinstance(sqlite.compile().checkpointer, SqliteSaver)
    finally:
        default.close()
        sqlite.close()


def test_postgres_model_semantic_change_rejected_before_decision_or_effect(pg_database):
    database, _ = pg_database
    migrate_postgres_checkpoints(database.engine.url)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    first = _runtime(database, simulator)
    try:
        pending = first.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        first.close()
    recreated = _runtime(database, simulator, model_config=ModelConfig(model="r07-other-model"))
    try:
        with pytest.raises(CheckpointCompatibilityError, match="semantic_configuration_changed"):
            recreated.resume_approval(run_id=pending.run.id, actor=APPROVER, approved=True)
        assert recreated.llm.calls == []
        assert simulator.mutation_history() == ()
        with database.session() as session:
            assert ApprovalRepository(session).get_for_run(pending.run.id).status.value == "PENDING"
    finally:
        recreated.close()
