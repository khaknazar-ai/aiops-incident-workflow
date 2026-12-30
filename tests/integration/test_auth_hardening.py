from __future__ import annotations

import secrets

import pytest
from fastapi.testclient import TestClient

from agentops.api.auth import BrowserSessionManager, principal_from_value
from agentops.api.main import create_app
from agentops.domain import Action, AgentRun, ApprovalRequest, Incident, RiskLevel, Severity
from agentops.persistence import (
    ActionRepository,
    AgentRunRepository,
    ApprovalRepository,
    AuditEventRow,
    Database,
    IncidentRepository,
    OutboxRow,
)


def client_and_approval() -> tuple[TestClient, Database, ApprovalRequest]:
    database = Database("sqlite+pysqlite:///:memory:")
    app = create_app(
        database,
        api_keys={
            "viewer": "viewer-1:viewer",
            "auditor": "auditor-1:auditor",
            "approver": "approver-1:approver",
        },
        auto_create_schema=True,
        session_secret=secrets.token_urlsafe(48),
        browser_origins=("http://testserver",),
    )
    incident = Incident(
        title="approval",
        description="synthetic",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="fixture",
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
    return TestClient(app, headers={"Origin": "http://testserver"}), database, approval


def test_public_demo_signing_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="public"):
        BrowserSessionManager("agentops-local-session-change-me-2026")


def test_unrelated_signed_admin_cookie_cannot_approve() -> None:
    client, database, approval = client_and_approval()
    token, csrf = BrowserSessionManager(secrets.token_urlsafe(48)).issue(
        principal_from_value({"actor_id": "unregistered", "role": "admin"})
    )
    client.cookies.set("agentops_session", token)
    response = client.post(
        f"/dashboard/approvals/{approval.id}/approve",
        data={"csrf_token": csrf},
        follow_redirects=False,
    )
    assert response.status_code == 401
    with database.session() as session:
        assert ApprovalRepository(session).require(approval.id).status.value == "PENDING"
        assert session.query(OutboxRow).count() == 0


def test_auditor_can_inspect_but_cannot_mutate() -> None:
    client, _, approval = client_and_approval()
    headers = {"X-API-Key": "auditor"}
    for route in ("/api/v1/audit-events", "/api/v1/incidents", "/dashboard/audit"):
        assert client.get(route, headers=headers).status_code == 200
    assert (
        client.post(
            f"/api/v1/approvals/{approval.id}/approve", headers=headers, json={}
        ).status_code
        == 403
    )
    assert client.post("/api/v1/incidents", headers=headers, json={}).status_code == 403


def test_denied_approval_retains_redacted_audit_and_no_wakeup() -> None:
    client, database, approval = client_and_approval()
    response = client.post(
        f"/api/v1/approvals/{approval.id}/approve",
        headers={"X-API-Key": "viewer"},
        json={"reason": "untrusted reason"},
    )
    assert response.status_code == 403
    with database.session() as session:
        event = session.query(AuditEventRow).filter_by(event_type="authorization.denied").one()
        assert event.actor_id == "viewer-1"
        assert event.entity_id == str(approval.id)
        assert event.run_id == str(approval.run_id)
        assert "untrusted reason" not in str(event.payload_json)
        assert ApprovalRepository(session).require(approval.id).status.value == "PENDING"
        assert session.query(OutboxRow).count() == 0


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://attacker.invalid", "Sec-Fetch-Site": "cross-site"},
        {"Origin": "null"},
        {"Origin": "http://testserver.attacker.invalid"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
)
def test_cross_origin_login_cannot_replace_session(headers: dict[str, str]) -> None:
    client, _, _ = client_and_approval()
    response = client.post(
        "/dashboard/login",
        headers=headers,
        data={"api_key": "approver"},
        follow_redirects=False,
    )
    assert response.status_code == 403
    assert "set-cookie" not in response.headers


def test_same_origin_login_is_preserved() -> None:
    client, _, _ = client_and_approval()
    response = client.post(
        "/dashboard/login",
        headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
        data={"api_key": "approver"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert client.get("/dashboard/approvals").status_code == 200


def test_matching_untrusted_host_and_origin_cannot_create_session() -> None:
    client, _, _ = client_and_approval()
    response = client.post(
        "/dashboard/login",
        headers={"Host": "attacker.invalid", "Origin": "http://attacker.invalid"},
        data={"api_key": "approver"},
        follow_redirects=False,
    )
    assert response.status_code == 403
    assert "set-cookie" not in response.headers


def test_browser_login_without_origin_is_rejected() -> None:
    client, _, _ = client_and_approval()
    client.headers.pop("Origin")
    assert client.post("/dashboard/login", data={"api_key": "approver"}).status_code == 403
