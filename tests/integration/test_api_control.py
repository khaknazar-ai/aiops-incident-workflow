from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from fastapi.testclient import TestClient

from agentops.api.main import create_app
from agentops.domain import (
    Action,
    AgentRun,
    AgentRunStatus,
    ApprovalRequest,
    Incident,
    RiskLevel,
    Severity,
)
from agentops.persistence import (
    ActionRepository,
    AgentRunRepository,
    ApiRequestIdempotencyRow,
    ApprovalRepository,
    Database,
    IncidentRepository,
    OutboxRow,
)
from agentops.worker.dispatch import DispatchMessage
from agentops.worker.tasks import CommandWorker


def _client() -> tuple[TestClient, Database]:
    database = Database("sqlite+pysqlite:///:memory:")
    app = create_app(
        database,
        api_keys={
            "admin-key": {"actor_id": "admin-1", "role": "admin"},
            "viewer-key": {"actor_id": "viewer-1", "role": "viewer"},
            "operator-key": {"actor_id": "operator-1", "role": "operator"},
            "approver-key": {"actor_id": "approver-1", "role": "approver"},
        },
        auto_create_schema=True,
    )
    return TestClient(app), database


def _incident_payload(title: str = "API incident") -> dict[str, str]:
    return {
        "title": title,
        "description": "control plane test",
        "service_name": "payments",
        "severity": "SEV2",
    }


def test_health_readiness_and_auth_scopes() -> None:
    client, _ = _client()
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200
    missing = client.post("/api/v1/incidents", json=_incident_payload())
    assert missing.status_code == 401
    viewer = client.post(
        "/api/v1/incidents",
        headers={"X-API-Key": "viewer-key"},
        json=_incident_payload(),
    )
    assert viewer.status_code == 403
    assert viewer.json()["error"]["code"] == "Forbidden"


def test_non_ascii_api_key_is_an_authentication_failure() -> None:
    client, _ = _client()

    response = client.get(
        "/api/v1/incidents",
        headers=[(b"X-API-Key", bytes([233]))],
    )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "Unauthenticated"


def test_incident_and_run_creation_are_durable_and_idempotent() -> None:
    client, database = _client()
    admin = {"X-API-Key": "admin-key"}
    first = client.post(
        "/api/v1/incidents",
        headers={**admin, "Idempotency-Key": "incident-1"},
        json=_incident_payload(),
    )
    assert first.status_code == 201
    assert (
        client.post(
            "/api/v1/incidents",
            headers={**admin, "Idempotency-Key": "incident-1"},
            json=_incident_payload(),
        ).json()["id"]
        == first.json()["id"]
    )
    conflict = client.post(
        "/api/v1/incidents",
        headers={**admin, "Idempotency-Key": "incident-1"},
        json=_incident_payload("edited"),
    )
    assert conflict.status_code == 409

    incident_id = first.json()["id"]
    run_payload = {"workflow_name": "incident_triage", "parameters": {"mode": "safe"}}
    run = client.post(
        f"/api/v1/incidents/{incident_id}/runs",
        headers={**admin, "Idempotency-Key": "run-1"},
        json=run_payload,
    )
    assert run.status_code == 202
    assert run.json()["status"] == "QUEUED"
    replay = client.post(
        f"/api/v1/incidents/{incident_id}/runs",
        headers={**admin, "Idempotency-Key": "run-1"},
        json=run_payload,
    )
    assert replay.status_code == 202
    assert replay.headers["X-Idempotent-Replay"] == "true"
    assert replay.json()["id"] == run.json()["id"]
    with database.session() as session:
        assert session.query(OutboxRow).filter_by(event_type="run.created").count() == 1
        assert session.query(ApiRequestIdempotencyRow).count() == 2


def test_run_cancel_is_idempotent_and_emits_one_durable_intent() -> None:
    client, database = _client()
    admin = {"X-API-Key": "admin-key"}
    incident = client.post("/api/v1/incidents", headers=admin, json=_incident_payload())
    run = client.post(
        f"/api/v1/incidents/{incident.json()['id']}/runs",
        headers=admin,
        json={},
    )
    run_id = run.json()["id"]

    first = client.post(f"/api/v1/runs/{run_id}/cancel", headers=admin)
    replay = client.post(f"/api/v1/runs/{run_id}/cancel", headers=admin)

    assert first.status_code == 202
    assert first.json()["status"] == "CANCELLED"
    assert first.json()["cancel_requested_at"] is not None
    assert replay.status_code == 202
    assert replay.json()["cancel_requested_at"] == first.json()["cancel_requested_at"]
    with database.session() as session:
        assert session.query(OutboxRow).filter_by(event_type="run.cancel_requested").count() == 1
        persisted = AgentRunRepository(session).require(run_id)
        assert persisted.status is AgentRunStatus.CANCELLED


def test_run_command_outcomes_projects_durable_worker_result() -> None:
    client, database = _client()
    admin = {"X-API-Key": "admin-key"}
    incident = client.post("/api/v1/incidents", headers=admin, json=_incident_payload())
    run = client.post(
        f"/api/v1/incidents/{incident.json()['id']}/runs",
        headers=admin,
        json={},
    )
    run_id = run.json()["id"]
    event_id = uuid4()
    event_key = f"run:{run_id}:cancel-outcome"
    now = datetime(2026, 9, 19, tzinfo=UTC)
    with database.session() as session:
        session.add(
            OutboxRow(
                id=str(event_id),
                event_key=event_key,
                event_type="run.cancel_requested",
                aggregate_type="agent_run",
                aggregate_id=run_id,
                payload_json={"run_id": run_id},
                created_at=now,
            )
        )
    message = DispatchMessage(
        event_id=event_id,
        event_key=event_key,
        event_type="run.cancel_requested",
        aggregate_type="agent_run",
        aggregate_id=run_id,
        payload={"run_id": run_id},
        attempt=1,
    )
    result = CommandWorker(
        lambda _message: {"status": "cancelled"},
        database=database,
        owner_id="api-outcome-worker",
        clock=lambda: now,
    ).handle(message)

    assert result.processed is True
    response = client.get(
        f"/api/v1/runs/{run_id}/command-outcomes",
        headers={"X-API-Key": "admin-key"},
    )
    assert response.status_code == 200
    projected = response.json()
    assert len(projected) == 1
    assert projected[0]["event_id"] == str(event_id)
    assert projected[0]["event_key"] == event_key
    assert projected[0]["event_type"] == "run.cancel_requested"
    assert projected[0]["aggregate_type"] == "agent_run"
    assert projected[0]["aggregate_id"] == run_id
    assert projected[0]["run_id"] == run_id
    assert projected[0]["status"] == "SUCCEEDED"
    assert projected[0]["attempt"] == 1
    assert projected[0]["result"] == {"value": {"status": "cancelled"}}
    assert projected[0]["error_code"] is None
    assert projected[0]["error_message"] is None
    assert projected[0]["created_at"].startswith("2026-09-19T00:00:00")
    assert projected[0]["updated_at"].startswith("2026-09-19T00:00:00")
    missing = client.get(
        f"/api/v1/runs/{uuid4()}/command-outcomes",
        headers={"X-API-Key": "admin-key"},
    )
    assert missing.status_code == 404


def test_running_run_cancel_records_intent_without_false_terminal_status() -> None:
    client, database = _client()
    admin = {"X-API-Key": "admin-key"}
    incident = client.post("/api/v1/incidents", headers=admin, json=_incident_payload())
    run = client.post(
        f"/api/v1/incidents/{incident.json()['id']}/runs",
        headers=admin,
        json={},
    )
    run_id = run.json()["id"]
    with database.session() as session:
        persisted = AgentRunRepository(session).require(run_id)
        persisted.transition_to(AgentRunStatus.RUNNING)
        AgentRunRepository(session).save(persisted)

    first = client.post(f"/api/v1/runs/{run_id}/cancel", headers=admin)
    replay = client.post(f"/api/v1/runs/{run_id}/cancel", headers=admin)

    assert first.status_code == 202
    assert first.json()["status"] == "RUNNING"
    assert first.json()["cancel_requested_at"] is not None
    assert replay.json()["status"] == "RUNNING"
    with database.session() as session:
        assert session.query(OutboxRow).filter_by(event_type="run.cancel_requested").count() == 1
        persisted = AgentRunRepository(session).require(run_id)
        assert persisted.status is AgentRunStatus.RUNNING
        assert persisted.cancel_requested_at is not None


def test_role_gates_and_r3_server_policy() -> None:
    client, _ = _client()
    operator = {"X-API-Key": "operator-key"}
    created = client.post(
        "/api/v1/incidents",
        headers=operator,
        json=_incident_payload(),
    )
    assert created.status_code == 201
    incident_id = created.json()["id"]
    viewer = client.post(
        f"/api/v1/incidents/{incident_id}/runs",
        headers={"X-API-Key": "viewer-key"},
        json={},
    )
    assert viewer.status_code == 403
    r3 = client.post(
        f"/api/v1/incidents/{incident_id}/runs",
        headers={"X-API-Key": "admin-key"},
        json={"risk_level": 3},
    )
    assert r3.status_code == 403


def test_approval_read_and_decision_are_durable_and_role_scoped() -> None:
    client, database = _client()
    incident = Incident(
        title="approval",
        description="approval API",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="seed",
    )
    run = AgentRun(incident_id=incident.id)
    action = Action(
        run_id=run.id,
        action_type="rollback",
        tool_name="rollback_deployment",
        parameters={"service": "payments", "target_version": "v1.2.3"},
        risk_level=RiskLevel.R2,
    )
    approval = ApprovalRequest(
        action_id=action.id,
        run_id=run.id,
        tool_name=action.tool_name,
        original_parameters=action.parameters,
    )
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        ActionRepository(session).save(action)
        ApprovalRepository(session).save(approval)

    approval_url = f"/api/v1/approvals/{approval.id}"
    assert client.get(approval_url, headers={"X-API-Key": "approver-key"}).status_code == 200
    forbidden = client.post(
        f"{approval_url}/approve",
        headers={"X-API-Key": "operator-key"},
        json={},
    )
    assert forbidden.status_code == 403
    decided = client.post(
        f"{approval_url}/approve",
        headers={"X-API-Key": "approver-key"},
        json={"approved_parameters": {"service": "payments", "target_version": "v1.2.2"}},
    )
    assert decided.status_code == 200
    assert decided.json()["status"] == "APPROVED_WITH_CHANGES"
    replay = client.post(
        f"{approval_url}/approve",
        headers={"X-API-Key": "approver-key"},
        json={"approved_parameters": {"service": "payments", "target_version": "v1.2.2"}},
    )
    assert replay.status_code == 200
    assert replay.headers["X-Idempotent-Replay"] == "true"
    with database.session() as session:
        assert session.query(OutboxRow).filter_by(event_type="approval.decided").count() == 1
