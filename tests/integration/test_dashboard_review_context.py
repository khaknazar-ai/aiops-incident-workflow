"""New review context and saved-decision feedback boundaries."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import pytest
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
    ApprovalRepository,
    ApprovalRequestRow,
    Database,
    IncidentRepository,
)

NOTICE = "agentops_approval_notice"


@pytest.fixture
def client():
    app = create_app(
        Database("sqlite+pysqlite:///:memory:"),
        api_keys={
            "review-fixture-admin": {"actor_id": "reviewer", "role": "admin"},
            "review-fixture-limited": {
                "actor_id": "limited",
                "role": "custom",
                "scopes": ["approvals:read", "runs:read"],
            },
            "review-fixture-run-only": {
                "actor_id": "run-reader",
                "role": "custom",
                "scopes": ["runs:read"],
            },
        },
        session_secret="public-review-context-fixture-signing-secret",
        browser_origins=("http://testserver",),
        auto_create_schema=True,
    )
    with TestClient(app, headers={"Origin": "http://testserver"}) as result:
        yield result
    app.state.database.engine.dispose()


def seed(client, title="Payment review"):
    incident = Incident(
        title=title,
        description="Synthetic context fixture",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="fixture",
    )
    run = AgentRun(incident_id=incident.id, status=AgentRunStatus.WAITING_FOR_APPROVAL)
    action = Action(
        run_id=run.id,
        action_type="rollback",
        tool_name="rollback_deployment",
        parameters={"service": "payments", "target_version": "v1"},
        risk_level=RiskLevel.R2,
    )
    approval = ApprovalRequest(
        action_id=action.id,
        run_id=run.id,
        tool_name=action.tool_name,
        original_parameters=action.parameters,
    )
    with client.app.state.database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        ActionRepository(session).save(action)
        ApprovalRepository(session).save(approval)
    return run, approval


def login(client):
    response = client.post("/dashboard/login", data={"api_key": "review-fixture-admin"})
    assert response.status_code == 200


def decide(client, approval, decision):
    page = client.get("/dashboard/approvals?status=PENDING")
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
    return client.post(
        f"/dashboard/approvals/{approval.id}/{decision}",
        data={"csrf_token": csrf, "return_to": "/dashboard/approvals?status=PENDING"},
    )


def test_card_context_is_escaped_distinct_and_scope_limited(client):
    seed(client, 'Payment <img src=x onerror="alert(1)">')
    seed(client, "Inventory needs review")
    page = client.get("/dashboard/approvals", headers={"X-API-Key": "review-fixture-admin"})
    assert "Payment &lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in page.text
    assert "<h2>Inventory needs review</h2>" in page.text
    assert "<img src=x" not in page.text
    limited = client.get("/dashboard/approvals", headers={"X-API-Key": "review-fixture-limited"})
    assert limited.status_code == 200
    assert "Inventory needs review" not in limited.text and "Payment &lt;img" not in limited.text
    assert "<h2>rollback_deployment</h2>" in limited.text


def test_waiting_run_links_only_to_its_pending_reviews_with_read_scope(client):
    run, approval = seed(client)
    path = f"/dashboard/runs/{run.id}"
    header = {"X-API-Key": "review-fixture-admin"}
    page = client.get(path, headers=header)
    assert f"/dashboard/approvals?q={run.id}&amp;status=PENDING" in page.text
    destination = client.get(f"/dashboard/approvals?q={run.id}&status=PENDING", headers=header)
    assert "1 matching record" in destination.text and str(approval.id) in destination.text
    restricted = client.get(path, headers={"X-API-Key": "review-fixture-run-only"})
    assert "Review approval" not in restricted.text
    with client.app.state.database.session() as session:
        session.get(ApprovalRequestRow, str(approval.id)).status = "CANCELLED"
    assert "Review approval" not in client.get(path, headers=header).text


@pytest.mark.parametrize(
    "decision,message",
    [
        ("approve", "Request approved. Check the run for its outcome."),
        ("reject", "Request rejected. The proposed action was not authorized."),
    ],
)
def test_decision_notice_survives_empty_pending_filter_and_is_consumed(client, decision, message):
    run, approval = seed(client)
    login(client)
    response = decide(client, approval, decision)
    assert response.status_code == 200
    assert 'role="status"' in response.text and message in response.text
    assert "No matching records" in response.text
    assert f'href="/dashboard/runs/{run.id}">View run</a>' in response.text
    assert "status=PENDING" in str(response.url)
    assert 'role="status"' not in client.get(str(response.url)).text


@pytest.mark.parametrize("invalid", ["malformed", "pending", "other-actor", "stale", "header-only"])
def test_notice_pointer_cannot_invent_or_disclose_a_saved_decision(client, invalid):
    _, approval = seed(client)
    login(client)
    if invalid not in {"pending", "malformed"}:
        assert decide(client, approval, "approve").status_code == 200
        with client.app.state.database.session() as session:
            row = session.get(ApprovalRequestRow, str(approval.id))
            if invalid == "other-actor":
                row.decided_by = "another-reviewer"
            elif invalid == "stale":
                row.decided_at = datetime.now(UTC) - timedelta(minutes=3)
    client.cookies.set(
        NOTICE,
        "not-a-uuid" if invalid == "malformed" else str(approval.id),
        path="/dashboard/approvals",
    )
    headers = {"X-API-Key": "review-fixture-admin"} if invalid == "header-only" else {}
    response = client.get("/dashboard/approvals", headers=headers)
    assert response.status_code == 200
    assert 'role="status"' not in response.text
    assert any(
        f"{NOTICE}=" in value and "Max-Age=0" in value
        for value in response.headers.get_list("set-cookie")
    )
