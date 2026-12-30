from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi.testclient import TestClient

from agentops.api.main import create_app
from agentops.domain import (
    Action,
    AgentRun,
    ApprovalRequest,
    ApprovalStatus,
    Incident,
    RiskLevel,
    Severity,
)
from agentops.persistence import (
    ActionRepository,
    AgentRunRepository,
    ApprovalRepository,
    AuditEventRow,
    Database,
    IncidentRepository,
    OutboxRow,
)


def _client() -> TestClient:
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
        session_secret="dashboard-session-test-secret-0001",
        browser_origins=("http://testserver",),
    )
    return TestClient(app, headers={"Origin": "http://testserver"})


def test_dashboard_requires_auth_and_omits_unreadable_links() -> None:
    client = _client()
    assert client.get("/dashboard").status_code == 401
    operator = client.get("/dashboard", headers={"X-API-Key": "operator-key"})
    assert operator.status_code == 200
    assert "/dashboard/audit" not in operator.text
    assert "/dashboard/approvals" not in operator.text


def test_dashboard_navigation_stays_scoped_on_run_pages_and_preserves_long_text() -> None:
    client = _client()
    title = "long-" + "X" * 220 + "<script>alert(1)</script>"
    incident = Incident(
        title=title,
        description="presentation boundary",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="fixture",
    )
    run = AgentRun(incident_id=incident.id)
    with client.app.state.database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
    home = client.get("/dashboard", headers={"X-API-Key": "operator-key"})
    assert title.replace("<", "&lt;").replace(">", "&gt;") in home.text
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in home.text
    page = client.get(f"/dashboard/runs/{run.id}", headers={"X-API-Key": "operator-key"})
    assert page.status_code == 200
    assert 'href="#main-content"' in page.text
    assert 'aria-current="page"' in page.text
    assert "/dashboard/approvals" not in page.text
    assert "/dashboard/audit" not in page.text
    assert "No events recorded" in page.text


def test_invalid_login_keeps_accessible_form_without_echoing_credentials() -> None:
    client = _client()
    wrong_key = "bad-credential-<script>do-not-reflect</script>"
    response = client.post("/dashboard/login", data={"api_key": wrong_key})
    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"
    assert 'role="alert"' in response.text
    assert 'type="password"' in response.text
    assert "do-not-reflect" not in response.text
    assert "Sign in" in response.text
    assert 'href="/dashboard/login"' in response.text


def test_dashboard_does_not_claim_expiry_is_a_decision_or_earliest_events_are_latest() -> None:
    client = _client()
    incident = Incident(
        title="Boundary semantics",
        description="UI list limits and lifecycle states",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="fixture",
    )
    run = AgentRun(incident_id=incident.id)
    with client.app.state.database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        for status in (ApprovalStatus.EXPIRED, ApprovalStatus.CANCELLED):
            action = Action(
                run_id=run.id,
                action_type="rollback",
                tool_name="rollback_deployment",
                parameters={"service": "payments", "target_version": "v1"},
                risk_level=RiskLevel.R2,
            )
            ActionRepository(session).save(action)
            ApprovalRepository(session).save(
                ApprovalRequest(
                    action_id=action.id,
                    run_id=run.id,
                    tool_name=action.tool_name,
                    original_parameters=action.parameters,
                    status=status,
                )
            )
        for index in range(201):
            session.add(
                AuditEventRow(
                    id=str(uuid4()),
                    event_key=f"ui-event-{index}",
                    occurred_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=index),
                    actor_type="system",
                    actor_id="fixture",
                    event_type=f"event-{index:03d}",
                    entity_type="run",
                    entity_id=str(run.id),
                    run_id=str(run.id),
                    payload_json={},
                )
            )
    headers = {"X-API-Key": "admin-key"}
    approvals = client.get("/dashboard/approvals", headers=headers)
    assert approvals.status_code == 200
    assert "Decided in this list" not in approvals.text
    assert "EXPIRED" in approvals.text and "CANCELLED" in approvals.text
    assert "<strong>2</strong><span>Not pending in this list</span>" in approvals.text
    assert "Approve exact parameters" not in approvals.text
    timeline = client.get(f"/dashboard/runs/{run.id}", headers=headers)
    assert timeline.status_code == 200
    assert "Oldest records appear first" in timeline.text
    assert "201 matching records" in timeline.text and "Page 1 of 2" in timeline.text
    assert "event-000" in timeline.text and "event-199" in timeline.text
    assert "event-200" not in timeline.text


def test_dashboard_escapes_incident_text_and_metrics_are_scoped() -> None:
    client = _client()
    created = client.post(
        "/api/v1/incidents",
        headers={"X-API-Key": "admin-key"},
        json={
            "title": "<script>alert(1)</script>",
            "description": "dashboard",
            "service_name": "payments",
            "severity": "SEV2",
        },
    )
    assert created.status_code == 201
    page = client.get("/dashboard", headers={"X-API-Key": "viewer-key"})
    assert page.status_code == 200
    assert "<script>alert(1)</script>" not in page.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page.text

    metrics = client.get("/metrics", headers={"X-API-Key": "viewer-key"})
    assert metrics.status_code == 200
    assert 'event="created"' in metrics.text
    assert created.json()["id"] not in metrics.text


def test_signed_browser_session_and_csrf_protect_approval_mutations() -> None:
    client = _client()
    database = client.app.state.database
    incident = Incident(
        title="approval",
        description="dashboard approval",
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

    invalid = client.post(
        "/dashboard/login",
        data={"api_key": "wrong-key"},
        follow_redirects=False,
    )
    assert invalid.status_code == 401
    login = client.post(
        "/dashboard/login",
        data={"api_key": "approver-key"},
        follow_redirects=False,
    )
    assert login.status_code == 303
    assert login.headers["location"] == "/dashboard"
    assert "HttpOnly" in login.headers["set-cookie"]
    assert "SameSite=strict" in login.headers["set-cookie"]
    session_token = client.cookies.get("agentops_session")
    assert session_token is not None

    page = client.get("/dashboard/approvals")
    assert page.status_code == 200
    assert "rollback_deployment" in page.text
    assert "risk=2" in page.text
    assert "Approve exact parameters" in page.text
    csrf_match = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
    assert csrf_match is not None
    csrf_token = csrf_match.group(1)

    missing_csrf = client.post(
        f"/dashboard/approvals/{approval.id}/approve",
        data={"reason": "reviewed"},
        follow_redirects=False,
    )
    assert missing_csrf.status_code == 403
    assert missing_csrf.json()["error"]["code"] == "CsrfRejected"

    client.cookies.set("agentops_session", f"{session_token}x")
    assert client.get("/dashboard/approvals").status_code == 401
    client.cookies.set("agentops_session", session_token)

    approved = client.post(
        f"/dashboard/approvals/{approval.id}/approve",
        data={"csrf_token": csrf_token, "reason": "reviewed"},
        follow_redirects=False,
    )
    replay = client.post(
        f"/dashboard/approvals/{approval.id}/approve",
        data={"csrf_token": csrf_token, "reason": "reviewed"},
        follow_redirects=False,
    )
    assert approved.status_code == 303
    assert replay.status_code == 303
    with database.session() as session:
        decided = ApprovalRepository(session).require(approval.id)
        assert decided.status.value == "APPROVED"
        assert session.query(OutboxRow).filter_by(event_type="approval.decided").count() == 1
