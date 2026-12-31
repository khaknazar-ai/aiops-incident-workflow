"""Browser-created simulator incidents are authorized, atomic and replay-safe."""

import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

import agentops.api.main as api_main
from agentops.api.main import create_app
from agentops.persistence import (
    AgentRunRow,
    ApiRequestIdempotencyRow,
    AuditEventRow,
    Database,
    IncidentRow,
    OutboxRow,
    SimulationEnvironmentRow,
)
from agentops.simulator import PersistentSimulator, ScenarioName

MODELS = (
    SimulationEnvironmentRow,
    IncidentRow,
    AgentRunRow,
    OutboxRow,
    AuditEventRow,
    ApiRequestIdempotencyRow,
)
SCOPES = ["incidents:read", "incidents:write", "runs:read", "runs:start"]


@pytest.fixture
def client(tmp_path):
    database = Database("sqlite+pysqlite:///" + (tmp_path / "demo.sqlite").as_posix())
    registry = {"public-demo-admin": {"actor_id": "demo-owner", "role": "admin"}}
    for missing in SCOPES:
        registry["missing-" + missing] = {
            "actor_id": "limited",
            "role": "custom",
            "scopes": [s for s in SCOPES if s != missing],
        }
    app = create_app(
        database,
        api_keys=registry,
        auto_create_schema=True,
        session_secret="public-demo-form-fixture-signing-secret",
        browser_origins=("http://testserver",),
    )
    with TestClient(app, headers={"Origin": "http://testserver"}) as browser:
        yield browser
    database.engine.dispose()


def counts(client):
    with client.app.state.database.session() as session:
        return tuple(session.query(model).count() for model in MODELS)


def form(client, key="public-demo-admin"):
    assert client.post("/dashboard/login", data={"api_key": key}).status_code == 200
    response = client.get("/dashboard/incidents/new")
    assert response.status_code == 200
    return {
        name: re.search(f'name="{name}" value="([^"]+)"', response.text).group(1)
        for name in ("csrf_token", "request_key")
    } | {
        "scenario": "bad-deployment",
        "title": "My payment investigation",
    }


def test_demo_get_is_read_only_and_creation_preserves_existing_environment(client):
    simulator = PersistentSimulator.create(client.app.state.database, ScenarioName.QUEUE_BACKLOG)
    environment_id = str(simulator.environment_identity.environment_id)
    with client.app.state.database.session() as session:
        before_state = deepcopy(session.get(SimulationEnvironmentRow, environment_id).state_json)
    before = counts(client)
    fields = form(client)
    assert counts(client) == before
    response = client.post("/dashboard/incidents/new", data=fields, follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].startswith(
        "/dashboard/runs/"
    )
    with client.app.state.database.session() as session:
        incident = session.query(IncidentRow).one()
        run = session.query(AgentRunRow).one()
        assert incident.title == fields["title"] and incident.active_run_id == run.id
        assert run.status == "QUEUED" and run.environment_id != str(
            simulator.environment_identity.environment_id
        )
        assert {row.event_key for row in session.query(OutboxRow).all()} == {
            f"incident:{incident.id}:created",
            f"run:{run.id}:created",
        }
    with client.app.state.database.session() as session:
        assert session.get(SimulationEnvironmentRow, environment_id).state_json == before_state
    assert counts(client) == (2, 1, 1, 2, 2, 1)


def test_browser_request_key_replays_same_run_and_rejects_changed_payload(client):
    fields = form(client)
    first = client.post("/dashboard/incidents/new", data=fields, follow_redirects=False)
    second = client.post("/dashboard/incidents/new", data=fields, follow_redirects=False)
    assert first.status_code == second.status_code == 303
    assert first.headers["location"] == second.headers["location"]
    before = counts(client)
    conflict = client.post("/dashboard/incidents/new", data=fields | {"title": "different"})
    assert conflict.status_code == 409 and counts(client) == before


def test_concurrent_browser_replays_create_one_environment_and_run(client):
    fields = form(client)

    def submit(_):
        response = client.post("/dashboard/incidents/new", data=fields, follow_redirects=False)
        return response.status_code, response.headers.get("location")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, range(2)))
    assert results[0] == results[1] and results[0][0] == 303
    assert counts(client) == (1, 1, 1, 2, 2, 1)


def test_failure_before_response_binding_rolls_back_entire_creation(client, monkeypatch):
    fields = form(client)

    def fail(*args, **kwargs):
        raise RuntimeError("injected binding failure")

    monkeypatch.setattr(api_main, "_save_response_binding", fail)
    with pytest.raises(RuntimeError, match="injected binding failure"):
        client.post("/dashboard/incidents/new", data=fields)
    assert counts(client) == (0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize("missing", SCOPES)
def test_demo_creation_requires_all_scopes_before_any_write(client, missing):
    client.post("/dashboard/login", data={"api_key": "missing-" + missing})
    assert client.get("/dashboard/incidents/new").status_code == 403
    assert client.post("/dashboard/incidents/new", data={}).status_code == 403
    assert counts(client) == (0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize(
    "failure", ["missing-token", "wrong-token", "foreign-origin", "header-only"]
)
def test_demo_creation_requires_browser_csrf_and_same_origin(client, failure):
    fields = form(client)
    headers = {}
    if failure == "missing-token":
        fields.pop("csrf_token")
    elif failure == "wrong-token":
        fields["csrf_token"] = "invalid"
    elif failure == "foreign-origin":
        headers["Origin"] = "http://untrusted.invalid"
    else:
        client.cookies.clear()
        headers["X-API-Key"] = "public-demo-admin"
    response = client.post("/dashboard/incidents/new", data=fields, headers=headers)
    assert response.status_code == (401 if failure == "header-only" else 403)
    assert counts(client) == (0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize(
    "invalid",
    [
        {"scenario": "unknown"},
        {"title": "x" * 301},
        {"title": "line\nbreak"},
        {"request_key": "not-a-uuid"},
        {"environment_id": "do-not-reuse"},
    ],
)
def test_invalid_demo_form_is_recoverable_and_creates_nothing(client, invalid):
    fields = form(client)
    response = client.post("/dashboard/incidents/new", data=fields | invalid)
    assert response.status_code == 422 and 'role="alert"' in response.text
    assert 'name="request_key"' in response.text and "Create and investigate" in response.text
    assert counts(client) == (0, 0, 0, 0, 0, 0)


def test_form_groups_incidents_from_outage_reports_and_creates_one(client):
    fields = form(client)
    page = client.get("/dashboard/incidents/new").text
    before, grouped = page.split('<optgroup label="Based on public outage reports">')
    grouped = grouped.split("</optgroup>")[0]
    assert re.findall(r'<option value="([^"]+)"', before) == [
        "bad-deployment",
        "connection-pool-exhaustion",
        "external-dependency-outage",
        "queue-backlog",
        "invalid-configuration",
    ]
    assert re.findall(r'<option value="([^"]+)"', grouped) == [
        item.value for item in ScenarioName if item.value.startswith(("ref-", "new-"))
    ]
    assert ">One host stalls</option>" in grouped
    assert ">Logins slow after peak</option>" in grouped
    fields["scenario"] = "ref-one-host-stalls"
    response = client.post("/dashboard/incidents/new", data=fields, follow_redirects=False)
    assert response.status_code == 303
    with client.app.state.database.session() as session:
        assert session.query(SimulationEnvironmentRow).one().scenario == "ref-one-host-stalls"
