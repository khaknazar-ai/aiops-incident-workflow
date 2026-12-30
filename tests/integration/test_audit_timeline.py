from __future__ import annotations

from fastapi.testclient import TestClient

from agentops.api.main import create_app
from agentops.persistence import AuditEventRow, Database


class FailingTelemetry:
    def record_audit(self, event_type: str, payload: dict[str, object]) -> None:
        raise RuntimeError(f"telemetry unavailable for {event_type}")


def _client(telemetry: object | None = None) -> tuple[TestClient, Database]:
    database = Database("sqlite+pysqlite:///:memory:")
    app = create_app(
        database,
        api_keys={
            "admin-key": {"actor_id": "admin-1", "role": "admin"},
            "viewer-key": {"actor_id": "viewer-1", "role": "viewer"},
            "operator-key": {"actor_id": "operator-1", "role": "operator"},
        },
        auto_create_schema=True,
        telemetry=telemetry,
    )
    return TestClient(app), database


def _incident(title: str = "timeline incident") -> dict[str, str]:
    return {
        "title": title,
        "description": "S13 timeline test",
        "service_name": "payments",
        "severity": "SEV2",
    }


def test_timeline_and_audit_are_redacted_and_survive_new_app_instance() -> None:
    client, database = _client()
    incident = client.post(
        "/api/v1/incidents", headers={"X-API-Key": "admin-key"}, json=_incident()
    )
    assert incident.status_code == 201
    run = client.post(
        f"/api/v1/incidents/{incident.json()['id']}/runs",
        headers={"X-API-Key": "admin-key"},
        json={
            "parameters": {
                "api_key": "do-not-persist",
                "message": "<script>keep as text</script>",
            }
        },
    )
    assert run.status_code == 202
    run_id = run.json()["id"]

    restarted = _client_for_database(database)
    timeline = restarted.get(
        f"/api/v1/runs/{run_id}/timeline",
        headers={"X-API-Key": "viewer-key"},
    )
    assert timeline.status_code == 200
    payloads = [item["payload"] for item in timeline.json()]
    assert any(
        payload.get("configuration", {}).get("parameters", {}).get("api_key") == "[REDACTED]"
        for payload in payloads
    )
    assert any(
        payload.get("configuration", {}).get("parameters", {}).get("message")
        == "<script>keep as text</script>"
        for payload in payloads
    )

    audit = restarted.get("/api/v1/audit-events", headers={"X-API-Key": "viewer-key"})
    assert audit.status_code == 200
    assert all(
        item["payload"].get("configuration", {}).get("api_key") != "do-not-persist"
        for item in audit.json()
    )
    with database.session() as session:
        assert session.query(AuditEventRow).count() == 2


def _client_for_database(database: Database) -> TestClient:
    return TestClient(
        create_app(
            database,
            api_keys={
                "viewer-key": {"actor_id": "viewer-1", "role": "viewer"},
            },
        )
    )


def test_failing_telemetry_does_not_rollback_durable_audit() -> None:
    client, database = _client(FailingTelemetry())
    response = client.post(
        "/api/v1/incidents",
        headers={"X-API-Key": "admin-key"},
        json=_incident("telemetry failure"),
    )
    assert response.status_code == 201
    with database.session() as session:
        row = session.query(AuditEventRow).one()
        assert row.event_type == "incident.created"
