from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

import agentops.api.main as api_main
from agentops.api.main import create_app
from agentops.persistence import Database, EvaluationRunRow

API_KEYS = {
    "admin-key": {"actor_id": "admin-1", "role": "admin"},
    "viewer-key": {"actor_id": "viewer-1", "role": "viewer"},
    "operator-key": {"actor_id": "operator-1", "role": "operator"},
    "approver-key": {"actor_id": "approver-1", "role": "approver"},
}


def _client(database: Database | None = None) -> tuple[TestClient, Database]:
    database = database or Database("sqlite+pysqlite:///:memory:")
    app = create_app(database, api_keys=API_KEYS, auto_create_schema=True)
    return TestClient(app), database


def test_evaluation_run_is_persisted_idempotently_and_reads_do_not_recompute(
    monkeypatch,
) -> None:
    client, database = _client()
    original = api_main.run_evaluation
    calls = 0

    def counted_run(**kwargs):
        nonlocal calls
        calls += 1
        return original(**kwargs)

    monkeypatch.setattr(api_main, "run_evaluation", counted_run)
    headers = {"X-API-Key": "operator-key", "Idempotency-Key": "evaluation-77"}
    first = client.post(
        "/api/v1/evaluations",
        headers=headers,
        json={"mode": "fake", "seed": 77},
    )
    replay = client.post(
        "/api/v1/evaluations",
        headers=headers,
        json={"mode": "fake", "seed": 77},
    )

    assert first.status_code == 201
    assert replay.status_code == 201
    assert replay.headers["X-Idempotent-Replay"] == "true"
    assert replay.json() == first.json()
    assert calls == 1
    summary = first.json()
    assert summary["mode"] == "fake"
    assert summary["seed"] == 77
    assert summary["denominator"] > 0
    assert (
        summary["pass_count"] + summary["fail_count"] + summary["unavailable_count"]
        == summary["denominator"]
    )
    report = client.get(
        f"/api/v1/evaluations/{summary['id']}/report",
        headers={"X-API-Key": "viewer-key"},
    )
    listing = client.get(
        "/api/v1/evaluations",
        headers={"X-API-Key": "viewer-key"},
    )
    detail = client.get(
        f"/api/v1/evaluations/{summary['id']}",
        headers={"X-API-Key": "viewer-key"},
    )
    dashboard = client.get(
        f"/dashboard/evaluations/{summary['id']}",
        headers={"X-API-Key": "viewer-key"},
    )

    assert report.status_code == 200
    assert report.json()["manifest_digest"] == summary["manifest_digest"]
    assert len(report.json()["scores"]) == summary["denominator"]
    assert listing.json() == [summary]
    assert detail.json() == summary
    assert dashboard.status_code == 200
    assert "canonical-bad-deployment" in dashboard.text
    assert "not an external LLM benchmark" in dashboard.text
    assert calls == 1
    with database.session() as session:
        assert session.query(EvaluationRunRow).count() == 1


def test_evaluation_api_enforces_scopes_validation_conflicts_and_not_found() -> None:
    client, _ = _client()
    payload = {"mode": "rule", "seed": 12}

    assert client.post("/api/v1/evaluations", json=payload).status_code == 401
    assert (
        client.post(
            "/api/v1/evaluations",
            headers={"X-API-Key": "viewer-key"},
            json=payload,
        ).status_code
        == 403
    )
    created = client.post(
        "/api/v1/evaluations",
        headers={"X-API-Key": "operator-key", "Idempotency-Key": "fixed-key"},
        json=payload,
    )
    assert created.status_code == 201
    conflict = client.post(
        "/api/v1/evaluations",
        headers={"X-API-Key": "operator-key", "Idempotency-Key": "fixed-key"},
        json={"mode": "rule", "seed": 13},
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "IdempotencyConflict"
    assert (
        client.post(
            "/api/v1/evaluations",
            headers={"X-API-Key": "operator-key"},
            json={"mode": "unknown", "seed": 1},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/evaluations",
            headers={"X-API-Key": "operator-key"},
            json={"mode": "fake", "seed": -1},
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"/api/v1/evaluations/{uuid4()}",
            headers={"X-API-Key": "approver-key"},
        ).status_code
        == 404
    )


def test_evaluation_report_survives_application_recreation(tmp_path: Path) -> None:
    path = tmp_path / "evaluation-api.sqlite"
    url = f"sqlite+pysqlite:///{path.as_posix()}"
    first_client, first_database = _client(Database(url))
    created = first_client.post(
        "/api/v1/evaluations",
        headers={"X-API-Key": "admin-key"},
        json={"mode": "fake", "seed": 44},
    )
    assert created.status_code == 201
    evaluation_id = created.json()["id"]
    first_database.engine.dispose()

    second_client, second_database = _client(Database(url))
    report = second_client.get(
        f"/api/v1/evaluations/{evaluation_id}/report",
        headers={"X-API-Key": "viewer-key"},
    )
    assert report.status_code == 200
    assert report.json()["manifest"]["seed"] == 44
    second_database.engine.dispose()
