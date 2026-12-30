"""New CPU-only identity admission, migration and recovery acceptance cases."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic.command import check, upgrade
from alembic.config import Config
from sqlalchemy import text, update

from agentops.checkpoint import CheckpointCompatibilityError
from agentops.domain import (
    AgentRun,
    AgentRunStatus,
    ApprovalStatus,
    Incident,
    IncidentStatus,
    Severity,
)
from agentops.llm import FakeLLMClient, ModelConfig
from agentops.model_identity import model_configuration_identity
from agentops.persistence import (
    AgentRunRepository,
    AgentRunRow,
    ApprovalRepository,
    AuditEventRow,
    CheckpointRepository,
    Database,
    IncidentRepository,
    RunLeaseFencedError,
    RunLeaseRepository,
    StaleWriteError,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime

APPROVER = Actor(actor_id="identity-reviewer", role=Role.APPROVER)


def _seed(tmp_path: Path):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    incident = Incident(
        title="Identity recovery",
        description="Deterministic fixture",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(
        incident_id=incident.id, environment_id=simulator.environment_identity.environment_id
    )
    run.transition_to(AgentRunStatus.QUEUED)
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
    return database, simulator, run


def _runtime(tmp_path, database, simulator, *, config=None, client=None, **kwargs):
    return IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        client,
        model_config=config,
        database=database,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        **kwargs,
    )


def _pending(tmp_path):
    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator)
    try:
        pending = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
    finally:
        runtime.close()
    assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
    return database, simulator, pending


def test_identity_survives_database_reopen_operational_changes_and_one_effect(tmp_path):
    database, simulator, pending = _pending(tmp_path)
    original = pending.run.model_configuration
    assert original is not None
    url = database.engine.url
    environment_id = simulator.environment_identity.environment_id
    database.engine.dispose()
    reopened = Database(url.render_as_string(hide_password=False))
    simulator2 = PersistentSimulator(reopened, environment_id)
    runtime = _runtime(
        tmp_path, reopened, simulator2, config=ModelConfig(timeout_seconds=24, max_retries=1)
    )
    try:
        result = runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        assert result.run.status is AgentRunStatus.SUCCEEDED
        assert result.run.model_configuration == original
        assert len(simulator2.mutation_history()) == 1
        with reopened.session() as session:
            stored = AgentRunRepository(session).require(pending.run.id)
            metadata = CheckpointRepository(session).get_for_run(stored.id)
            assert stored.model_configuration == original
            assert metadata.metadata_json["model_configuration_id"] == original.configuration_id
        assert (
            runtime.last_graph.get_state(runtime.last_config).values["model_configuration_id"]
            == original.configuration_id
        )
    finally:
        runtime.close()
        reopened.engine.dispose()


@pytest.mark.parametrize(
    "change", [{"model": "changed-model"}, {"temperature": 0.7}, {"max_output_chars": 3000}]
)
def test_semantic_change_rejected_before_decision_calls_or_effects(tmp_path, change):
    database, simulator, pending = _pending(tmp_path)
    client = FakeLLMClient()
    runtime = _runtime(tmp_path, database, simulator, config=ModelConfig(**change), client=client)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="semantic_configuration_changed"):
            runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        assert client.calls == []
        assert simulator.mutation_history() == ()
        with database.session() as session:
            assert (
                ApprovalRepository(session).get_for_run(pending.run.id).status
                is ApprovalStatus.PENDING
            )
            events = (
                session.query(AuditEventRow)
                .filter_by(event_type="runtime.model_configuration.rejected")
                .all()
            )
            assert len(events) == 1
            assert events[0].payload_json == {
                "code": "ModelConfigurationIncompatible",
                "reason": "semantic_configuration_changed",
            }
            assert (
                AgentRunRepository(session).require(pending.run.id).model_configuration
                == pending.run.model_configuration
            )
    finally:
        runtime.close()
        database.engine.dispose()


def test_unbound_started_legacy_run_is_not_silently_adopted(tmp_path):
    database, simulator, pending = _pending(tmp_path)
    with database.session() as session:
        session.execute(
            update(AgentRunRow)
            .where(AgentRunRow.id == str(pending.run.id))
            .values(model_configuration_json=None)
        )
    runtime = _runtime(tmp_path, database, simulator)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="identity_missing"):
            runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        with database.session() as session:
            assert AgentRunRepository(session).require(pending.run.id).model_configuration is None
        assert simulator.mutation_history() == ()
    finally:
        runtime.close()
        database.engine.dispose()


def test_stale_progress_cannot_clear_or_rebind_identity(tmp_path):
    database, _, pending = _pending(tmp_path)
    try:
        with database.session() as session:
            stale = AgentRunRepository(session).require(pending.run.id)
            stale.model_configuration = None
            AgentRunRepository(session).save(stale)
            assert stale.model_configuration == pending.run.model_configuration
        with database.session() as session:
            changed = AgentRunRepository(session).require(pending.run.id)
            changed.model_configuration = model_configuration_identity(
                FakeLLMClient(), ModelConfig(model="other")
            )
            with pytest.raises(StaleWriteError, match="immutable"):
                AgentRunRepository(session).save(changed)
    finally:
        database.engine.dispose()


def test_running_recovery_rejects_new_config_before_replayed_read(tmp_path):
    database, simulator, run = _seed(tmp_path)
    gateway = ToolGateway(simulator, database=database)
    call = gateway.call

    class SimulatedProcessLoss(BaseException):
        pass

    def lose_runtime_after_read(*args, **kwargs):
        call(*args, **kwargs)
        raise SimulatedProcessLoss

    gateway.call = lose_runtime_after_read
    runtime = IncidentTriageRuntime(
        simulator, gateway, database=database, checkpoint_path=tmp_path / "checkpoints.sqlite"
    )
    try:
        with pytest.raises(SimulatedProcessLoss):
            runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
    finally:
        runtime.close()
    recovered = _runtime(tmp_path, database, simulator, config=ModelConfig(model="other"))
    try:
        with pytest.raises(CheckpointCompatibilityError, match="semantic_configuration_changed"):
            recovered.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert recovered.llm.calls == []
        assert simulator.mutation_history() == ()
    finally:
        recovered.close()
        database.engine.dispose()


def test_fence_is_not_bypassed_by_identity_admission(tmp_path):
    database, simulator, pending = _pending(tmp_path)
    now = datetime.now(UTC)
    runtime = _runtime(tmp_path, database, simulator, lease_owner_id="old", lease_clock=lambda: now)
    try:
        runtime._hydrate_pending_context(pending.run.id)
        runtime._acquire_reservation()
        runtime._acquire_lease()
        with database.session() as session:
            RunLeaseRepository(session).acquire(
                pending.run.id,
                owner_id="replacement",
                now=now + timedelta(seconds=31),
                ttl_seconds=30,
            )
        with pytest.raises(RunLeaseFencedError):
            runtime._ensure_model_configuration(allow_bind=False)
        assert simulator.mutation_history() == ()
    finally:
        runtime.close()
        database.engine.dispose()


def test_fresh_0020_migration_preserves_legacy_rows_without_fabricated_identity(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("AGENTOPS_DATABASE_URL", raising=False)
    monkeypatch.delenv("AGENTOPS_DATABASE_PASSWORD", raising=False)
    url = f"sqlite+pysqlite:///{(tmp_path / 'migration.sqlite').as_posix()}"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    upgrade(config, "0019_browser_session_revocations")
    database = Database(url)
    # Insert with pre-0020 SQL: ORM metadata already describes the new column.
    with database.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO incidents (id,title,description,service_name,severity,status,"
                "detected_at,created_by,version) VALUES ('retained','old incident','fixture',"
                "'payment-service','SEV2','OPEN','2026-10-23','fixture',1)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO agent_runs (id,incident_id,status,workflow_name,workflow_version,"
                "state_schema_version,policy_version,tool_registry_version,thread_id,"
                "step_count,llm_call_count,tool_call_count) VALUES ('old-run','retained',"
                "'QUEUED','incident_triage','0.1.0',1,'0.1.0','0.1.0','old-thread',0,0,0)"
            )
        )
    upgrade(config, "head")
    check(config)
    try:
        with database.engine.connect() as connection:
            row = connection.execute(
                text("SELECT thread_id,model_configuration_json FROM agent_runs WHERE id='old-run'")
            ).one()
            assert row == ("old-thread", None)
            assert (
                connection.execute(
                    text("SELECT title FROM incidents WHERE id='retained'")
                ).scalar_one()
                == "old incident"
            )
            assert (
                connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
                == "0023_incident_updated_at"
            )
    finally:
        database.engine.dispose()


def test_new_run_after_incident_reopen_can_use_new_model_without_rebinding_old_run(tmp_path):
    database, simulator, pending = _pending(tmp_path)
    runtime = _runtime(tmp_path, database, simulator)
    try:
        runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
    finally:
        runtime.close()
    fresh_environment = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    with database.session() as session:
        incident = IncidentRepository(session).require(pending.incident.id)
        incident.transition_to(IncidentStatus.OPEN)
        IncidentRepository(session).save(incident)
        new_run = AgentRun(
            incident_id=incident.id,
            environment_id=fresh_environment.environment_identity.environment_id,
        )
        new_run.transition_to(AgentRunStatus.QUEUED)
        AgentRunRepository(session).save(new_run)
    runtime2 = _runtime(
        tmp_path, database, fresh_environment, config=ModelConfig(model="new-model")
    )
    try:
        result = runtime2.run_existing(run_id=new_run.id, environment_id=new_run.environment_id)
        assert result.run.model_configuration_id != pending.run.model_configuration_id
        with database.session() as session:
            assert (
                AgentRunRepository(session).require(pending.run.id).model_configuration
                == pending.run.model_configuration
            )
        assert len(simulator.mutation_history()) == 1
        assert fresh_environment.mutation_history() == ()
    finally:
        runtime2.close()
        database.engine.dispose()


def test_checkpoint_identity_tamper_has_audit_and_does_not_admit_decision(tmp_path):
    database, simulator, pending = _pending(tmp_path)
    with database.session() as session:
        metadata = CheckpointRepository(session).get_for_run(pending.run.id)
        metadata.metadata_json = {**metadata.metadata_json, "model_configuration_id": "0" * 64}
    runtime = _runtime(tmp_path, database, simulator)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="checkpoint_identity_mismatch"):
            runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        with database.session() as session:
            assert (
                ApprovalRepository(session).get_for_run(pending.run.id).status
                is ApprovalStatus.PENDING
            )
            event = (
                session.query(AuditEventRow)
                .filter_by(event_type="runtime.model_configuration.rejected")
                .one()
            )
            assert event.payload_json["reason"] == "checkpoint_identity_mismatch"
        assert simulator.mutation_history() == ()
    finally:
        runtime.close()
        database.engine.dispose()


def test_post_effect_checkpoint_recovery_keeps_identity_and_single_receipt(tmp_path):
    database, simulator, pending = _pending(tmp_path)

    def lose_runtime(point):
        if point == "after_graph_checkpoint":
            raise RuntimeError("identity post-effect fixture loss")

    runtime = _runtime(tmp_path, database, simulator, fault_injector=lose_runtime)
    try:
        with pytest.raises(RuntimeError, match="identity post-effect fixture loss"):
            runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
    finally:
        runtime.close()
    assert len(simulator.mutation_history()) == 1
    recovered = _runtime(tmp_path, database, simulator, config=ModelConfig(timeout_seconds=25))
    try:
        result = recovered.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        assert result.run.status is AgentRunStatus.SUCCEEDED
        assert result.run.model_configuration == pending.run.model_configuration
        assert len(simulator.mutation_history()) == 1
    finally:
        recovered.close()
        database.engine.dispose()


def test_running_recovery_with_same_identity_keeps_binding(tmp_path):
    database, simulator, run = _seed(tmp_path)
    gateway = ToolGateway(simulator, database=database)
    call = gateway.call

    class RuntimeLoss(BaseException):
        pass

    def lose_after_read(*args, **kwargs):
        call(*args, **kwargs)
        raise RuntimeLoss

    gateway.call = lose_after_read
    runtime = IncidentTriageRuntime(
        simulator, gateway, database=database, checkpoint_path=tmp_path / "checkpoints.sqlite"
    )
    try:
        with pytest.raises(RuntimeLoss):
            runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
    finally:
        runtime.close()
    with database.session() as session:
        identity = AgentRunRepository(session).require(run.id).model_configuration
    recovered = _runtime(tmp_path, database, simulator)
    try:
        result = recovered.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert result.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        assert result.run.model_configuration == identity
        result = recovered.resume_approval(actor=APPROVER, approved=True, run_id=run.id)
        assert result.run.model_configuration == identity
        assert result.run.status is AgentRunStatus.SUCCEEDED
        assert len(simulator.mutation_history()) == 1
    finally:
        recovered.close()
        database.engine.dispose()
