from contextlib import nullcontext
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from os import link
from threading import Event, Thread
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from agentops.checkpoint import (
    CheckpointCompatibilityError,
    FencedCheckpointSaver,
    SqliteCheckpointStore,
)
from agentops.domain import Incident, Severity
from agentops.persistence import (
    Database,
    IncidentRepository,
    PersistenceError,
    RunLeaseFencedError,
    RunLeaseRepository,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime


def setup_runtime(tmp_path, *, durable=True):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    now = datetime(2026, 10, 14, tzinfo=UTC)
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=tmp_path / "checkpoint.sqlite" if durable else None,
        lease_clock=lambda: now,
    )
    runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    runtime._acquire_lease()
    return database, runtime, now


def write(runtime, operation, config):
    store = runtime._checkpoint_store
    config = deepcopy(config)
    latest = store.saver.get_tuple(runtime.last_config)
    for key in ("checkpoint_ns", "checkpoint_id"):
        config["configurable"].setdefault(key, latest.config["configurable"][key])
    if operation == "put":
        checkpoint = deepcopy(latest.checkpoint)
        checkpoint["id"] = str(uuid4())
        checkpoint["channel_values"]["stale_probe"] = True
        store.saver.put(config, checkpoint, {}, {})
    else:
        store.saver.put_writes(config, [("stale_probe", True)], "late-task")


def counts(runtime):
    connection = runtime._checkpoint_store.connection
    return tuple(
        connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("checkpoints", "writes")
    )


@pytest.mark.parametrize("operation", ["put", "put_writes"])
def test_old_generation_cannot_append_checkpoint_after_takeover(tmp_path, operation):
    database, runtime, now = setup_runtime(tmp_path)
    before = counts(runtime)
    try:
        with database.session() as session:
            replacement = RunLeaseRepository(session).acquire(
                runtime._run.id,
                owner_id="replacement",
                now=now + timedelta(seconds=31),
                ttl_seconds=30,
            )
            assert replacement.generation > runtime._lease_generation
        with pytest.raises(RunLeaseFencedError):
            write(runtime, operation, runtime.last_config)
        assert counts(runtime) == before
    finally:
        runtime.close()
        database.engine.dispose()


@pytest.mark.parametrize("operation", ["put", "put_writes"])
def test_checkpoint_writer_rejects_another_thread_even_with_current_lease(tmp_path, operation):
    database, runtime, _ = setup_runtime(tmp_path)
    before = counts(runtime)
    try:
        config = deepcopy(runtime.last_config)
        config["configurable"]["thread_id"] = "foreign-thread"
        with pytest.raises(CheckpointCompatibilityError):
            write(runtime, operation, config)
        assert counts(runtime) == before
    finally:
        runtime.close()
        database.engine.dispose()


def test_explicit_checkpointer_cannot_bypass_runtime_lease_fence(tmp_path):
    database, runtime, now = setup_runtime(tmp_path)
    try:
        graph = runtime.compile(checkpointer=InMemorySaver())
        checkpoint = runtime._checkpoint_store.saver.get_tuple(runtime.last_config).checkpoint
        with database.session() as session:
            RunLeaseRepository(session).acquire(
                runtime._run.id,
                owner_id="replacement",
                now=now + timedelta(seconds=31),
                ttl_seconds=30,
            )
        with pytest.raises(RunLeaseFencedError):
            graph.checkpointer.put(runtime.last_config, checkpoint, {}, {})
    finally:
        runtime.close()
        database.engine.dispose()


def test_custom_durable_saver_is_bound_to_current_runtime_without_checkpoint_path(tmp_path):
    database, runtime, now = setup_runtime(tmp_path, durable=False)
    external = SqliteCheckpointStore(tmp_path / "external.sqlite")
    try:
        graph = runtime.compile(checkpointer=external.saver)
        checkpoint = runtime.last_graph.checkpointer.get_tuple(runtime.last_config).checkpoint
        config = deepcopy(runtime.last_config)
        config["configurable"]["checkpoint_ns"] = ""
        with database.session() as session:
            RunLeaseRepository(session).acquire(
                runtime._run.id,
                owner_id="replacement",
                now=now + timedelta(seconds=31),
                ttl_seconds=30,
            )
        with pytest.raises(RunLeaseFencedError):
            graph.checkpointer.put(config, checkpoint, {}, {})
        assert external.connection.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 0
    finally:
        external.close()
        runtime.close()
        database.engine.dispose()


def test_foreign_guard_is_rejected_without_silently_discarding_its_policy(tmp_path):
    database, runtime, _ = setup_runtime(tmp_path)
    try:
        saver = FencedCheckpointSaver(InMemorySaver(), lambda _config: nullcontext())
        with pytest.raises(CheckpointCompatibilityError, match="foreign fenced"):
            runtime.compile(checkpointer=saver)
    finally:
        runtime.close()
        database.engine.dispose()


def test_hardlink_to_domain_file_is_rejected_as_checkpoint_path(tmp_path):
    database, runtime, _ = setup_runtime(tmp_path)
    alias = tmp_path / "domain-alias.sqlite"
    link(tmp_path / "domain.sqlite", alias)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="separate"):
            IncidentTriageRuntime(
                runtime.simulator,
                runtime.gateway,
                database=database,
                checkpoint_path=alias,
            )
    finally:
        runtime.close()
        database.engine.dispose()


def test_domain_and_checkpoint_cannot_share_sqlite_file(tmp_path):
    path = tmp_path / "shared.sqlite"
    database = Database(f"sqlite+pysqlite:///{path.as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="separate"):
            IncidentTriageRuntime(
                simulator,
                ToolGateway(simulator, database=database),
                database=database,
                checkpoint_path=path.parent / "." / path.name,
            )
    finally:
        database.engine.dispose()


def test_external_sqlite_saver_cannot_use_domain_file(tmp_path):
    database, runtime, _ = setup_runtime(tmp_path)
    external = SqliteCheckpointStore(tmp_path / "domain.sqlite")
    try:
        with pytest.raises(CheckpointCompatibilityError, match="separate"):
            runtime.compile(checkpointer=external.saver)
    finally:
        external.close()
        runtime.close()
        database.engine.dispose()


def test_checkpoint_deletion_requires_current_thread_and_generation(tmp_path):
    database, runtime, now = setup_runtime(tmp_path)
    saver = runtime._checkpoint_store.saver
    before = counts(runtime)
    try:
        with pytest.raises(CheckpointCompatibilityError):
            saver.delete_thread("foreign-thread")
        with database.session() as session:
            RunLeaseRepository(session).acquire(
                runtime._run.id,
                owner_id="replacement",
                now=now + timedelta(seconds=31),
                ttl_seconds=30,
            )
        with pytest.raises(RunLeaseFencedError):
            saver.delete_thread(runtime._run.thread_id)
        assert counts(runtime) == before
    finally:
        runtime.close()
        database.engine.dispose()


def test_checkpoint_deletion_delegates_after_current_lease_admission(tmp_path):
    database, runtime, _ = setup_runtime(tmp_path)
    try:
        assert counts(runtime)[0] > 0
        runtime._checkpoint_store.saver.delete_thread(runtime._run.thread_id)
        assert counts(runtime) == (0, 0)
    finally:
        runtime.close()
        database.engine.dispose()


def test_memory_database_sessions_do_not_share_overlapping_transactions():
    database = Database("sqlite+pysqlite:///:memory:")
    entered, attempted, acquired, release = (Event() for _ in range(4))
    errors = []

    def first():
        try:
            with database.session():
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("first transaction was not released")
        except Exception as error:
            errors.append(error)

    def second():
        attempted.set()
        try:
            with database.session():
                acquired.set()
        except Exception as error:
            errors.append(error)

    threads = [Thread(target=first), Thread(target=second)]
    try:
        threads[0].start()
        assert entered.wait(2)
        threads[1].start()
        assert attempted.wait(2)
        assert not acquired.wait(0.2)
        release.set()
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
        assert acquired.is_set()
        assert errors == []
    finally:
        release.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=5)
        database.engine.dispose()


def test_nested_memory_session_cannot_commit_outer_work():
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    incident = Incident(
        title="transaction probe",
        description="outer transaction must roll back",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    try:
        with pytest.raises(RuntimeError, match="outer failure"):
            with database.session() as outer:
                IncidentRepository(outer).save(incident)
                with database.session() as inner:
                    assert IncidentRepository(inner).require(incident.id).id == incident.id
                raise RuntimeError("outer failure")
        with database.session() as session:
            assert IncidentRepository(session).get(incident.id) is None
    finally:
        database.engine.dispose()


def test_caught_nested_failure_marks_memory_transaction_for_rollback():
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    incident = Incident(
        title="nested failure",
        description="caught nested failure must prevent outer commit",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    try:
        with pytest.raises(PersistenceError, match="outer transaction cannot commit"):
            with database.session() as outer:
                IncidentRepository(outer).save(incident)
                with pytest.raises(RuntimeError):
                    with database.session():
                        raise RuntimeError("nested failure")
        with database.session() as session:
            assert IncidentRepository(session).get(incident.id) is None
    finally:
        database.engine.dispose()


def test_next_node_waits_for_prior_durable_checkpoint_commit(tmp_path, monkeypatch):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=tmp_path / "checkpoint.sqlite",
    )
    admitted, release, entered = (Event() for _ in range(3))
    original_put = SqliteSaver.put
    original_interrupt = runtime._human_approval_interrupt
    results, errors = [], []

    def held_put(self, config, checkpoint, *args, **kwargs):
        if checkpoint.get("channel_values", {}).get("phase") == "approval":
            admitted.set()
            if not release.wait(8):
                raise TimeoutError("checkpoint commit was not released")
        return original_put(self, config, checkpoint, *args, **kwargs)

    def next_node(state):
        entered.set()
        return original_interrupt(state)

    def run():
        try:
            results.append(runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT))
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(SqliteSaver, "put", held_put)
    runtime._human_approval_interrupt = next_node
    thread = Thread(target=run)
    try:
        thread.start()
        assert admitted.wait(5)
        assert not entered.wait(0.2), "next node crossed an uncommitted checkpoint"
        release.set()
        thread.join(timeout=8)
        assert not thread.is_alive()
        assert errors == []
        assert results[0].run.status.value == "WAITING_FOR_APPROVAL"
        assert entered.is_set()
    finally:
        release.set()
        thread.join(timeout=8)
        runtime.close()
        database.engine.dispose()


def test_takeover_cannot_interleave_admitted_checkpoint_write(tmp_path, monkeypatch):
    database, runtime, now = setup_runtime(tmp_path)
    admitted, release, attempted, taken = (Event() for _ in range(4))
    errors = []
    original = SqliteSaver.put

    def paused_put(self, *args, **kwargs):
        admitted.set()
        if not release.wait(5):
            raise TimeoutError("test did not release admitted checkpoint write")
        return original(self, *args, **kwargs)

    def writer():
        try:
            write(runtime, "put", runtime.last_config)
        except Exception as error:
            errors.append(error)

    def replacement():
        attempted.set()
        try:
            with database.session() as session:
                RunLeaseRepository(session).acquire(
                    runtime._run.id,
                    owner_id="replacement",
                    now=now + timedelta(seconds=31),
                    ttl_seconds=30,
                )
            taken.set()
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(SqliteSaver, "put", paused_put)
    old_thread, new_thread = Thread(target=writer), Thread(target=replacement)
    try:
        old_thread.start()
        assert admitted.wait(3)
        new_thread.start()
        assert attempted.wait(2)
        assert not taken.wait(0.2), "takeover crossed an admitted checkpoint transaction"
        release.set()
        old_thread.join(timeout=5)
        new_thread.join(timeout=5)
        assert not old_thread.is_alive() and not new_thread.is_alive()
        assert errors == []
        assert taken.is_set()
    finally:
        release.set()
        old_thread.join(timeout=5)
        if new_thread.ident is not None:
            new_thread.join(timeout=5)
        runtime.close()
        database.engine.dispose()
