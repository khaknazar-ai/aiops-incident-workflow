"""Visible resume admission and server-owned activity time on disposable SQLite."""

from datetime import UTC, datetime, timedelta
from io import StringIO
from uuid import UUID, uuid4

import pytest
from alembic.command import check, upgrade
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import MetaData, Table, create_engine

import agentops.persistence as persistence
from agentops.api.main import create_app
from agentops.checkpoint import CheckpointCompatibilityError
from agentops.domain import AgentRun, AgentRunStatus, Incident, Severity
from agentops.llm import ModelConfig
from agentops.persistence import (
    AgentRunRepository,
    AuditEventRow,
    Database,
    IncidentRepository,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime

HEADERS = {"X-API-Key": "operator-state-fictional-key"}
ACTOR = Actor(actor_id="operator-state-fixture", role=Role.ADMIN)
REASON = "Fictional operator admission"


def _app(database):
    return create_app(
        database,
        api_keys={
            "operator-state-fictional-key": {
                "actor_id": ACTOR.actor_id,
                "role": "admin",
            }
        },
        auto_create_schema=False,
    )


def _runtime(database, simulator, path, **kwargs):
    return IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=path,
        **kwargs,
    )


def _pending(tmp_path):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'activity.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    with TestClient(_app(database)) as client:
        created = client.post(
            "/api/v1/incidents",
            headers=HEADERS,
            json={
                "title": "Visible activity fixture",
                "description": "Synthetic",
                "service_name": "payment-service",
                "severity": "SEV2",
            },
        )
        assert created.status_code == 201
        queued = client.post(
            f"/api/v1/incidents/{created.json()['id']}/runs",
            headers=HEADERS,
            json={
                "environment_id": str(simulator.environment_identity.environment_id),
                "scenario": "bad-deployment",
            },
        )
        assert queued.status_code == 202
        run_id = UUID(queued.json()["id"])
        assert queued.json()["status"] == "QUEUED"
    path = tmp_path / "checkpoints.sqlite"
    runtime = _runtime(database, simulator, path)
    try:
        pending = runtime.run_existing(
            run_id=run_id, environment_id=simulator.environment_identity.environment_id
        )
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
    finally:
        runtime.close()
    return database, simulator, path, pending


def _read_updated(client, incident_id):
    response = client.get(f"/api/v1/incidents/{incident_id}", headers=HEADERS)
    assert response.status_code == 200
    return response.json()["updated_at"]


def test_approval_is_not_running_until_worker_admission_and_history_survives_reopen(tmp_path):
    database, simulator, path, pending = _pending(tmp_path)
    with TestClient(_app(database)) as client:
        before = _read_updated(client, pending.incident.id)
        decision = client.post(
            f"/api/v1/approvals/{pending.state['proposed_action']['approval_request_id']}/approve",
            headers=HEADERS,
            json={"reason": REASON},
        )
        assert decision.status_code == 200
        assert (
            client.get(f"/api/v1/runs/{pending.run.id}", headers=HEADERS).json()["status"]
            == "WAITING_FOR_APPROVAL"
        )
        queued_page = client.get(f"/dashboard/runs/{pending.run.id}", headers=HEADERS)
        assert "Approval recorded. Resume has not started." in queued_page.text
        assert _read_updated(client, pending.incident.id) == before
        runtime = _runtime(database, simulator, path)
        runtime._hydrate_pending_context(pending.run.id)
        runtime.last_graph = runtime.compile()
        runtime.last_config = {"configurable": {"thread_id": pending.run.thread_id}}
        invoke = runtime.last_graph.invoke
        admitted = []

        def observe_actual_admission(*args, **kwargs):
            visible = client.get(f"/api/v1/runs/{pending.run.id}", headers=HEADERS).json()
            assert visible["status"] == "RUNNING"
            page = client.get(f"/dashboard/runs/{pending.run.id}", headers=HEADERS)
            assert "badge running" in page.text or ">RUNNING<" in page.text
            assert "Resume has not started" not in page.text
            current = _read_updated(client, pending.incident.id)
            assert current > before
            assert _read_updated(client, pending.incident.id) == current
            admitted.append(current)
            return invoke(*args, **kwargs)

        runtime.last_graph.invoke = observe_actual_admission
        try:
            result = runtime.resume_approval(
                run_id=pending.run.id, actor=ACTOR, approved=True, reason=REASON
            )
            assert result.run.status is AgentRunStatus.SUCCEEDED
            assert len(simulator.mutation_history()) == 1 and len(admitted) == 1
        finally:
            runtime.close()
    database.engine.dispose()
    reopened = Database(database.engine.url.render_as_string(hide_password=False))
    try:
        with TestClient(_app(reopened)) as client:
            run = client.get(f"/api/v1/runs/{pending.run.id}", headers=HEADERS).json()
            assert run["status"] == "SUCCEEDED" and run["thread_id"] == pending.run.thread_id
            timeline = client.get(f"/api/v1/runs/{pending.run.id}/timeline", headers=HEADERS).json()
            assert sum(item["event_type"] == "runtime.resumed" for item in timeline) == 1
            assert (
                "runtime.resumed"
                in client.get(f"/dashboard/runs/{pending.run.id}", headers=HEADERS).text
            )
            updated = _read_updated(client, pending.incident.id)
            page = client.get("/dashboard", headers=HEADERS)
            assert "<th>Updated</th>" in page.text and 'data-label="Updated"' in page.text
            assert "<th>Detected</th>" not in page.text
            assert datetime.fromisoformat(updated.replace("Z", "+00:00")).isoformat() in page.text
            assert _read_updated(client, pending.incident.id) == updated
            duplicate = _runtime(
                reopened,
                PersistentSimulator(reopened, simulator.environment_identity.environment_id),
                path,
            )
            try:
                assert (
                    duplicate.resume_approval(
                        run_id=pending.run.id, actor=ACTOR, approved=True, reason=REASON
                    ).run.status
                    is AgentRunStatus.SUCCEEDED
                )
            finally:
                duplicate.close()
            assert _read_updated(client, pending.incident.id) == updated
    finally:
        reopened.engine.dispose()


@pytest.mark.parametrize("decision", ["reject", "cancel"])
def test_reject_and_cancel_do_not_claim_running_resume(tmp_path, decision):
    database, simulator, path, pending = _pending(tmp_path)
    try:
        with TestClient(_app(database)) as client:
            if decision == "reject":
                approval_id = pending.state["proposed_action"]["approval_request_id"]
                response = client.post(
                    f"/api/v1/approvals/{approval_id}/reject",
                    headers=HEADERS,
                    json={"reason": REASON},
                )
                assert response.status_code == 200
                assert (
                    "Rejection recorded."
                    in client.get(f"/dashboard/runs/{pending.run.id}", headers=HEADERS).text
                )
            else:
                assert (
                    client.post(
                        f"/api/v1/runs/{pending.run.id}/cancel", headers=HEADERS
                    ).status_code
                    == 202
                )
            runtime = _runtime(database, simulator, path)
            try:
                result = runtime.resume_approval(
                    run_id=pending.run.id, actor=ACTOR, approved=decision != "reject", reason=REASON
                )
                assert result.run.status.value == (
                    "BLOCKED" if decision == "reject" else "CANCELLED"
                )
                assert simulator.mutation_history() == ()
            finally:
                runtime.close()
            with database.session() as session:
                assert (
                    session.query(AuditEventRow)
                    .filter_by(run_id=str(pending.run.id), event_type="runtime.resumed")
                    .count()
                    == 0
                )
            assert (
                "Resume has not started"
                not in client.get(f"/dashboard/runs/{pending.run.id}", headers=HEADERS).text
            )
    finally:
        database.engine.dispose()


def test_configuration_refusal_does_not_admit_running_or_touch_incident(tmp_path):
    database, simulator, path, pending = _pending(tmp_path)
    try:
        with TestClient(_app(database)) as client:
            before = _read_updated(client, pending.incident.id)
            runtime = _runtime(
                database,
                simulator,
                path,
                model_config=ModelConfig(model="different-fictional-model"),
            )
            try:
                with pytest.raises(CheckpointCompatibilityError):
                    runtime.resume_approval(
                        run_id=pending.run.id, actor=ACTOR, approved=True, reason=REASON
                    )
                assert runtime.llm.calls == []
            finally:
                runtime.close()
            assert (
                client.get(f"/api/v1/runs/{pending.run.id}", headers=HEADERS).json()["status"]
                == "WAITING_FOR_APPROVAL"
            )
            assert _read_updated(client, pending.incident.id) == before
    finally:
        database.engine.dispose()


def test_incident_activity_ignores_polling_counters_stale_clock_and_old_run(tmp_path, monkeypatch):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'clock.sqlite').as_posix()}")
    database.create_schema()
    now = datetime(2026, 10, 24, tzinfo=UTC)
    clock = [now]
    monkeypatch.setattr(persistence, "utc_now", lambda: clock[0])
    incident = Incident(
        title="Clock fixture",
        description="Synthetic",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="fixture",
    )
    run = AgentRun(incident_id=incident.id)
    incident.active_run_id = run.id
    run.transition_to(AgentRunStatus.QUEUED)
    try:
        with database.session() as session:
            IncidentRepository(session).save(incident)
            AgentRunRepository(session).save(run)
        stale = incident.model_copy(deep=True)
        clock[0] += timedelta(seconds=1)
        run.transition_to(AgentRunStatus.RUNNING)
        with database.session() as session:
            AgentRunRepository(session).save(run)
        expected = clock[0]
        clock[0] += timedelta(seconds=1)
        with database.session() as session:
            IncidentRepository(session).save(stale)
            run.tool_call_count += 1
            AgentRunRepository(session).save(run)
            assert IncidentRepository(session).require(incident.id).updated_at == expected
        old_run = AgentRun(incident_id=incident.id)
        old_run.transition_to(AgentRunStatus.QUEUED)
        with database.session() as session:
            AgentRunRepository(session).save(old_run)
            assert IncidentRepository(session).require(incident.id).updated_at == expected
        stale.title = "Changed title"
        stale.version += 1
        with database.session() as session:
            IncidentRepository(session).save(stale)
            assert IncidentRepository(session).require(incident.id).updated_at == clock[0]
        persisted = clock[0]
        clock[0] += timedelta(seconds=1)
        with pytest.raises(RuntimeError, match="rollback fixture"):
            with database.session() as session:
                changed = IncidentRepository(session).require(incident.id)
                changed.title = "Rolled back"
                changed.version += 1
                IncidentRepository(session).save(changed)
                raise RuntimeError("rollback fixture")
        with database.session() as session:
            assert IncidentRepository(session).require(incident.id).updated_at == persisted
    finally:
        database.engine.dispose()


def test_updated_at_migration_keeps_legacy_time_unknown_and_has_no_drift(tmp_path):
    url = f"sqlite+pysqlite:///{(tmp_path / 'migrate.sqlite').as_posix()}"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    upgrade(config, "0022_hypothesis_lineage")
    engine = create_engine(url)
    incident_id = uuid4()
    detected = datetime(2026, 10, 20, tzinfo=UTC)
    legacy = Table("incidents", MetaData(), autoload_with=engine)
    with engine.begin() as connection:
        connection.execute(
            legacy.insert().values(
                id=str(incident_id),
                title="Legacy clock fixture",
                description="Synthetic",
                service_name="payments",
                severity="SEV2",
                status="OPEN",
                detected_at=detected,
                created_by="fixture",
                version=1,
            )
        )
    engine.dispose()
    upgrade(config, "head")
    check(config)
    database = Database(url)
    try:
        with database.session() as session:
            incident = IncidentRepository(session).require(incident_id)
            assert incident.updated_at is None and incident.detected_at == detected
        with TestClient(_app(database)) as client:
            assert _read_updated(client, incident_id) is None
            assert (
                'data-label="Updated"><span class="muted">Not recorded</span>'
                in client.get("/dashboard", headers=HEADERS).text
            )
    finally:
        database.engine.dispose()


def test_postgres_updated_at_migration_is_nullable_additive_ddl():
    buffer = StringIO()
    config = Config("alembic.ini", output_buffer=buffer)
    config.set_main_option("sqlalchemy.url", "postgresql+psycopg://localhost/unused")
    upgrade(config, "0022_hypothesis_lineage:head", sql=True)
    ddl = buffer.getvalue()
    assert "ADD COLUMN updated_at TIMESTAMP WITH TIME ZONE" in ddl
    assert "UPDATE incidents" not in ddl and "DROP TABLE" not in ddl
