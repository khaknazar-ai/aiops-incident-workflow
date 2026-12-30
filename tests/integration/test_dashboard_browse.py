from __future__ import annotations

import html
import re
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from agentops.api.main import create_app
from agentops.domain import (
    Action,
    AgentRun,
    ApprovalRequest,
    ApprovalStatus,
    Incident,
    IncidentStatus,
    RiskLevel,
    Severity,
)
from agentops.persistence import (
    ActionRepository,
    AgentRunRepository,
    ApprovalRepository,
    AuditEventRow,
    Database,
    EvaluationRunRow,
    IncidentRepository,
    ObservationRow,
    OutboxRow,
)

ADMIN = {"X-API-Key": "public-browse-admin-key"}
NOW = datetime(2026, 10, 15, tzinfo=UTC)


@pytest.fixture
def client() -> TestClient:
    return TestClient(
        create_app(
            Database("sqlite+pysqlite:///:memory:"),
            api_keys={
                "public-browse-admin-key": {"actor_id": "browse", "role": "admin"},
                "public-browse-operator-key": {"actor_id": "browse-op", "role": "operator"},
            },
            session_secret="public-browse-test-signing-secret-2026",
            browser_origins=("http://testserver",),
            auto_create_schema=True,
        ),
        headers={"Origin": "http://testserver"},
    )


def _incident(index: int, **changes) -> Incident:
    return Incident(
        **{
            "id": UUID(int=index + 1),
            "title": f"incident-{index:03d}",
            "description": "not searched hidden description",
            "service_name": "payments",
            "severity": Severity.SEV2,
            "created_by": "fixture",
            "detected_at": NOW,
            **changes,
        }
    )


def _next(text: str) -> str:
    match = re.search(r'<a[^>]+href="([^"]+)"[^>]*>Next</a>', text)
    assert match is not None, text
    return html.unescape(match.group(1))


def test_incidents_search_all_records_literal_wildcards_and_stable_tied_pages(client) -> None:
    with client.app.state.database.session() as session:
        for index in range(211):
            incident = _incident(index)
            if index == 0:
                incident.title = "literal 50%_off / <img src=x onerror=alert(1)>"
            elif index == 1:
                incident.title = "literal 50XYZQoff"
            elif index == 2:
                incident.title = r"path a\b"
            elif index == 3:
                incident.title = "path ab"
            IncidentRepository(session).save(incident)
    response = client.get("/dashboard?q=50%25_off&service=payments&severity=SEV2", headers=ADMIN)
    assert response.status_code == 200
    assert "incident-210" not in response.text
    assert "literal 50%_off" in response.text
    assert "&lt;img src=x onerror=alert(1)&gt;" in response.text
    assert "<img src=x" not in response.text
    assert "1 matching record" in response.text
    assert "literal 50XYZQoff" not in response.text
    backslash = client.get("/dashboard", params={"q": "a\\b"}, headers=ADMIN)
    assert "1 matching record" in backslash.text and "path ab" not in backslash.text
    first = client.get("/dashboard?page_size=25&service=payments", headers=ADMIN)
    second_url = _next(first.text)
    query = parse_qs(urlsplit(second_url).query)
    assert query["service"] == ["payments"] and query["page_size"] == ["25"]
    second = client.get(second_url, headers=ADMIN)
    first_ids = re.findall(r"<strong>(incident-\d+)</strong>", first.text)
    second_ids = re.findall(r"<strong>(incident-\d+)</strong>", second.text)
    assert first_ids == [f"incident-{i:03d}" for i in range(210, 185, -1)]
    assert second_ids == [f"incident-{i:03d}" for i in range(185, 160, -1)]
    assert set(first_ids).isdisjoint(second_ids)
    last = client.get("/dashboard?page=999&page_size=25", headers=ADMIN)
    assert "Page 9 of 9" in last.text and "literal 50%_off" in last.text
    assert ">Next</a>" not in last.text
    no_matches = client.get("/dashboard?q=not-found&status=OPEN&page=999", headers=ADMIN)
    assert "No matching records" in no_matches.text and "Page 1 of 1" in no_matches.text
    assert "not-found" in no_matches.text and ">Next</a>" not in no_matches.text


@pytest.mark.parametrize(
    "path",
    [
        "/dashboard?page=0",
        "/dashboard?page=-1",
        "/dashboard?page=1000001",
        "/dashboard?page=oops",
        "/dashboard?page_size=500",
        "/dashboard?page=1&page=2",
        "/dashboard?status=pretend",
        "/dashboard?severity=unknown",
        "/dashboard?unknown=x",
        "/dashboard?q=" + "x" * 161,
        "/dashboard?service=" + "x" * 201,
        "/dashboard/approvals?risk=9",
        "/dashboard/evaluations?mode=magic",
        "/dashboard/audit?actor_type=external",
        "/dashboard/audit?run_id=not-a-uuid",
        "/dashboard?q=bad%00value",
        "/dashboard?service=bad%0Avalue",
    ],
)
def test_invalid_browse_parameters_have_html_error_and_reset(client, path) -> None:
    response = client.get(path, headers=ADMIN)
    assert response.status_code == 422
    assert response.headers["content-type"].startswith("text/html")
    assert 'role="alert"' in response.text and "Reset filters" in response.text


def test_authorization_precedes_query_validation_and_reflection_is_escaped(client) -> None:
    assert client.get("/dashboard/approvals?risk=bad").status_code == 401
    assert (
        client.get(
            "/dashboard/approvals?risk=bad", headers={"X-API-Key": "public-browse-operator-key"}
        ).status_code
        == 403
    )
    response = client.get("/dashboard", params={"q": '"><script>alert(1)</script>'}, headers=ADMIN)
    assert response.status_code == 200
    assert "<script>alert(1)</script>" not in response.text
    assert "&lt;script&gt;" in response.text


def test_combined_incident_filters_and_matching_count_survive_next_page(client) -> None:
    with client.app.state.database.session() as session:
        for index in range(65):
            incident = _incident(index, title=f"common-{index:03d}")
            if index >= 35:
                if index % 3 == 0:
                    incident.status = IncidentStatus.CANCELLED
                elif index % 3 == 1:
                    incident.severity = Severity.SEV1
                else:
                    incident.service_name = "other-service"
            IncidentRepository(session).save(incident)
    first = client.get(
        "/dashboard?q=COMMON&status=OPEN&severity=SEV2&service=payments", headers=ADMIN
    )
    assert "35 matching records" in first.text
    second = client.get(_next(first.text), headers=ADMIN)
    assert "35 matching records" in second.text and "Page 2 of 2" in second.text
    assert "common-000" in second.text and "common-064" not in first.text + second.text


@pytest.mark.parametrize(
    "title,needle", [("СБОЙ оплаты", "СБОЙ"), ("ÉCHEC réseau", "ÉCHEC"), ("支付故障", "支付")]
)
def test_copied_non_ascii_search_is_not_changed_by_python_case_folding(
    client, title, needle
) -> None:
    with client.app.state.database.session() as session:
        IncidentRepository(session).save(_incident(0, title=title))
    response = client.get("/dashboard", params={"q": needle}, headers=ADMIN)
    assert response.status_code == 200
    assert f"<strong>{title}</strong>" in response.text
    assert "1 matching record" in response.text


def test_evaluation_filter_reaches_old_reports_and_audit_search_excludes_payload(client) -> None:
    with client.app.state.database.session() as session:
        for index in range(205):
            session.add(
                EvaluationRunRow(
                    id=str(UUID(int=index + 1)),
                    mode="graph" if index else "adversarial",
                    seed=77,
                    manifest_version="fixture",
                    manifest_digest="a" * 64,
                    source_revision="synthetic-ui-fixture",
                    cohort="contract",
                    denominator=1,
                    pass_count=0 if index == 0 else 1,
                    fail_count=1 if index == 0 else 0,
                    unavailable_count=0,
                    created_by="fixture",
                    created_at=NOW + timedelta(seconds=index),
                    report_json={"scores": []},
                )
            )
            session.add(
                AuditEventRow(
                    id=str(UUID(int=index + 1)),
                    event_key=f"event-{index}",
                    occurred_at=NOW + timedelta(seconds=index),
                    actor_type="system",
                    actor_id="fixture",
                    event_type="old.boundary" if index == 0 else "recent.event",
                    entity_type="fixture",
                    payload_json={"not_searchable": "payload-only-needle"},
                )
            )
    evaluation = client.get("/dashboard/evaluations?mode=adversarial", headers=ADMIN)
    assert "1 matching record" in evaluation.text and "adversarial" in evaluation.text
    audit = client.get("/dashboard/audit?event_type=old.boundary&actor_type=system", headers=ADMIN)
    assert "1 matching record" in audit.text and "old.boundary" in audit.text
    hidden = client.get("/dashboard/audit?q=payload-only-needle", headers=ADMIN)
    assert "No matching records" in hidden.text


def test_timeline_pages_are_run_scoped_and_reach_event_after_first_200(client) -> None:
    incident = _incident(0)
    run = AgentRun(incident_id=incident.id)
    with client.app.state.database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        for index in range(202):
            session.add(
                AuditEventRow(
                    id=str(UUID(int=index + 1)),
                    event_key=f"timeline-{index}",
                    occurred_at=NOW,
                    actor_type="system",
                    actor_id="fixture",
                    event_type=f"timeline-{index:03d}",
                    entity_type="run",
                    run_id=str(run.id),
                    payload_json={},
                )
            )
        session.add(
            AuditEventRow(
                id=str(uuid4()),
                event_key="other-run",
                occurred_at=NOW,
                actor_type="system",
                actor_id="fixture",
                event_type="other-run-event",
                entity_type="run",
                run_id=str(uuid4()),
                payload_json={},
            )
        )
    first = client.get(f"/dashboard/runs/{run.id}", headers=ADMIN)
    second = client.get(_next(first.text), headers=ADMIN)
    assert "timeline-000" in first.text and "timeline-200" not in first.text
    assert "timeline-200" in second.text and "timeline-000" not in second.text
    assert "other-run-event" not in first.text + second.text


def test_approval_return_context_is_local_and_validated_before_decision(client) -> None:
    incident = _incident(0)
    run = AgentRun(incident_id=incident.id)
    with client.app.state.database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        for index in range(202):
            action = Action(
                run_id=run.id,
                action_type="rollback",
                tool_name="rollback_deployment",
                parameters={"service": "payments", "target_version": "v1"},
                risk_level=RiskLevel.R2,
            )
            ActionRepository(session).save(action)
            approval = ApprovalRequest(
                action_id=action.id,
                run_id=run.id,
                tool_name=action.tool_name,
                original_parameters=action.parameters,
                requested_at=NOW + timedelta(seconds=index),
                status=ApprovalStatus.PENDING if index == 0 else ApprovalStatus.CANCELLED,
            )
            ApprovalRepository(session).save(approval)
            if index == 0:
                target_id = approval.id
        for sequence in range(20):
            session.add(
                ObservationRow(
                    id=str(uuid4()),
                    run_id=str(run.id),
                    sequence=sequence,
                    environment_id=str(uuid4()),
                    environment_version=1,
                    source_tool="fixture-read",
                    payload_json={"marker": f"evidence-marker-{sequence:02d}"},
                    observed_at=NOW,
                )
            )
    client.post("/dashboard/login", data={"api_key": "public-browse-admin-key"})
    context = "/dashboard/approvals?status=PENDING&risk=2&tool=rollback_deployment&page=999"
    response = client.get(context)
    assert "1 matching record" in response.text and "Approve exact parameters" in response.text
    assert "evidence-marker-00" not in response.text
    assert "evidence-marker-11" not in response.text
    assert "evidence-marker-12" in response.text and "evidence-marker-19" in response.text
    assert response.text.index("evidence-marker-12") < response.text.index("evidence-marker-19")
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', response.text).group(1)
    return_to = html.unescape(
        re.search(r'name="return_to" value="([^"]+)"', response.text).group(1)
    )
    for invalid in [
        "https://example.invalid/",
        "//example.invalid/",
        "/dashboard/audit",
        "/dashboard/approvals?status=NOPE",
        "/dashboard/approvals#bad",
        "/dashboard/approvals?page=1&page=2",
        "/%2f%2fexample.invalid",
        "/dashboard/approvals?q=bad%00value",
        "https://[invalid",
    ]:
        rejected = client.post(
            f"/dashboard/approvals/{target_id}/reject",
            data={"csrf_token": csrf, "return_to": invalid},
            follow_redirects=False,
        )
        assert rejected.status_code == 422
    duplicate = client.post(
        f"/dashboard/approvals/{target_id}/reject",
        content=f"csrf_token={csrf}&return_to=%2Fdashboard%2Fapprovals&return_to=%2Fdashboard%2Fapprovals",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        follow_redirects=False,
    )
    assert duplicate.status_code == 422
    with client.app.state.database.session() as session:
        assert ApprovalRepository(session).require(target_id).status is ApprovalStatus.PENDING
        assert session.query(OutboxRow).filter_by(event_type="approval.decided").count() == 0
    valid = client.post(
        f"/dashboard/approvals/{target_id}/reject",
        data={"csrf_token": csrf, "return_to": return_to},
        follow_redirects=False,
    )
    assert valid.status_code == 303
    assert parse_qs(urlsplit(valid.headers["location"]).query)["status"] == ["PENDING"]
    assert "No matching records" in client.get(valid.headers["location"]).text
