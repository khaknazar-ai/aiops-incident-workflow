from __future__ import annotations

import hashlib
import re
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

import agentops.api.auth as auth
from agentops.api.main import create_app
from agentops.domain import Action, AgentRun, ApprovalRequest, Incident, RiskLevel, Severity
from agentops.persistence import (
    ActionRepository,
    AgentRunRepository,
    ApprovalRepository,
    Database,
    IncidentRepository,
    OutboxRow,
)

SECRET = "public-s28-test-session-signing-secret-2026"
KEYS = {
    "public-admin": {"actor_id": "admin-<script>fixture</script>", "role": "admin"},
    "public-restricted": {"actor_id": "restricted-user", "role": "admin", "scopes": []},
}


def _client(database=None, *, secure=False):
    return TestClient(
        create_app(
            database or Database("sqlite+pysqlite:///:memory:"),
            api_keys=KEYS,
            auto_create_schema=True,
            session_secret=SECRET,
            session_cookie_secure=secure,
            browser_origins=("http://testserver",),
        ),
        headers={"Origin": "http://testserver"},
    )


def _login(client, key="public-admin"):
    response = client.post("/dashboard/login", data={"api_key": key}, follow_redirects=False)
    assert response.status_code == 303
    token = client.cookies.get("agentops_session")
    page = client.get("/dashboard/session")
    match = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
    assert match is not None
    return token, match.group(1)


def _count(client):
    with client.app.state.database.session() as session:
        return session.execute(
            text("SELECT count(*) FROM browser_session_revocations")
        ).scalar_one()


def test_current_session_identity_expiry_and_header_controls_are_escaped_and_not_cached():
    client = _client()
    token, csrf = _login(client)
    for path in ("/dashboard", "/dashboard/session", "/dashboard/approvals", "/dashboard/audit"):
        page = client.get(path)
        assert page.status_code == 200
        assert page.headers["cache-control"] == "no-store"
        assert "admin-&lt;script&gt;fixture&lt;/script&gt;" in page.text
        assert "admin-<script>fixture</script>" not in page.text
        assert 'action="/dashboard/logout"' in page.text and ">Sign out</button>" in page.text
        assert 'href="/dashboard/session"' in page.text
        assert token not in page.text
    current = client.get("/dashboard/session")
    assert "Issued" in current.text and "Expires" in current.text
    assert "Sign in again" in current.text and "UTC" in current.text
    assert csrf in current.text


def test_restricted_user_can_manage_and_end_own_session_without_business_scope():
    client = _client()
    landing = client.post(
        "/dashboard/login", data={"api_key": "public-restricted"}, follow_redirects=True
    )
    assert landing.status_code == 200 and "Current session" in landing.text
    assert landing.url.path == "/dashboard/session"
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', landing.text).group(1)
    assert client.get("/dashboard").status_code == 403
    assert client.get("/dashboard/session").status_code == 200
    out = client.post("/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False)
    assert out.status_code == 303
    assert client.get("/dashboard/session").status_code == 401


def test_logout_persists_digest_rejects_copied_cookie_across_apps_and_is_idempotent(tmp_path):
    url = "sqlite+pysqlite:///" + (tmp_path / "sessions.sqlite").as_posix()
    client = _client(Database(url))
    token, csrf = _login(client)
    out = client.post("/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False)
    assert out.status_code == 303 and out.headers["location"] == "/dashboard/login"
    assert "Max-Age=0" in out.headers["set-cookie"] and "Path=/" in out.headers["set-cookie"]
    assert "agentops_session" not in client.cookies
    with client.app.state.database.session() as session:
        rows = session.execute(text("SELECT * FROM browser_session_revocations")).mappings().all()
        assert len(rows) == 1
        assert rows[0]["token_hash"] == hashlib.sha256(token.encode()).hexdigest()
        assert token not in str(rows) and csrf not in str(rows) and "public-admin" not in str(rows)
    restarted = _client(Database(url))
    restarted.cookies.set("agentops_session", token)
    assert restarted.get("/dashboard").status_code == 401
    assert restarted.get("/dashboard/session").status_code == 401
    assert (
        restarted.post(
            "/dashboard/approvals/00000000-0000-0000-0000-000000000001/approve",
            data={"csrf_token": csrf},
        ).status_code
        == 401
    )
    repeated = restarted.post(
        "/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False
    )
    assert repeated.status_code == 303 and _count(restarted) == 1


def test_revoked_cookie_cannot_decide_a_real_pending_approval_or_enqueue_work():
    client = _client()
    incident = Incident(
        title="session fence",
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
    token, csrf = _login(client)
    assert (
        client.post(
            "/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False
        ).status_code
        == 303
    )
    client.cookies.set("agentops_session", token)
    for decision in ("approve", "reject"):
        result = client.post(
            f"/dashboard/approvals/{approval.id}/{decision}", data={"csrf_token": csrf}
        )
        assert result.status_code == 401
    with client.app.state.database.session() as session:
        assert ApprovalRepository(session).require(approval.id).status.value == "PENDING"
        assert session.query(OutboxRow).count() == 0


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "wrong",
        "duplicate",
        "foreign",
        "cross-origin",
        "null-origin",
        "missing-origin",
        "cross-site",
        "wrong-port",
    ],
)
def test_logout_rejection_preserves_cookie_and_revocation_state(case):
    client = _client()
    token, csrf = _login(client)
    data = {"csrf_token": csrf}
    headers = {}
    if case == "missing":
        data = {"reason": ""}  # Valid form encoding with no CSRF field.
    elif case == "wrong":
        data["csrf_token"] = "wrong"
    elif case == "foreign":
        _, data["csrf_token"] = _login(_client())
    elif case == "cross-origin":
        headers["Origin"] = "https://attacker.invalid"
    elif case == "null-origin":
        headers["Origin"] = "null"
    elif case == "wrong-port":
        headers["Origin"] = "http://testserver:8080"
    elif case == "missing-origin":
        client.headers.pop("Origin")
    elif case == "cross-site":
        headers["Sec-Fetch-Site"] = "cross-site"
    if case == "duplicate":
        response = client.post(
            "/dashboard/logout",
            content=f"csrf_token={csrf}&csrf_token={csrf}",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            follow_redirects=False,
        )
    else:
        response = client.post(
            "/dashboard/logout", data=data, headers=headers, follow_redirects=False
        )
    assert response.status_code == (422 if case == "duplicate" else 403)
    assert "set-cookie" not in response.headers and _count(client) == 0
    assert client.cookies.get("agentops_session") == token
    assert client.get("/dashboard/session").status_code == 200


def test_get_logout_is_not_a_mutation_and_independent_sessions_are_preserved():
    db = Database("sqlite+pysqlite:///:memory:")
    first, other = _client(db), _client(db)
    token, csrf = _login(first)
    other_token, _ = _login(other)
    assert first.get("/dashboard/logout").status_code == 405
    assert _count(first) == 0
    first.post("/dashboard/logout", data={"csrf_token": csrf})
    assert other.get("/dashboard/session").status_code == 200
    assert other.cookies.get("agentops_session") == other_token
    assert token != other_token


def test_reauthentication_rotates_only_current_session_and_bad_login_keeps_it():
    client = _client()
    old, old_csrf = _login(client)
    failed = client.post("/dashboard/login", data={"api_key": "bad-key"})
    assert failed.status_code == 401 and _count(client) == 0
    assert client.cookies.get("agentops_session") == old
    new, new_csrf = _login(client)
    assert old != new and old_csrf != new_csrf and _count(client) == 1
    client.cookies.set("agentops_session", old)
    assert client.get("/dashboard/session").status_code == 401


def test_expiry_is_html_on_get_json_on_post_and_never_renews(monkeypatch):
    client = _client()
    clock = SimpleNamespace(time=lambda: 1_800_000_000)
    monkeypatch.setattr(auth, "time", clock)
    token, csrf = _login(client)
    clock.time = lambda: 1_800_000_000 + 8 * 3600
    expired = client.get("/dashboard")
    assert expired.status_code == 401
    assert expired.headers["content-type"].startswith("text/html")
    assert 'href="/dashboard/login"' in expired.text and 'role="alert"' in expired.text
    assert "set-cookie" not in expired.headers
    denied = client.post(
        "/dashboard/approvals/00000000-0000-0000-0000-000000000001/reject",
        data={"csrf_token": csrf},
    )
    assert denied.status_code == 401 and denied.headers["content-type"].startswith(
        "application/json"
    )
    out = client.post("/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False)
    assert out.status_code == 303 and _count(client) == 0


def test_header_key_access_has_no_cookie_controls_and_survives_revoked_cookie():
    client = _client()
    token, csrf = _login(client)
    client.post("/dashboard/logout", data={"csrf_token": csrf})
    client.cookies.set("agentops_session", token)
    page = client.get("/dashboard", headers={"X-API-Key": "public-admin"})
    assert page.status_code == 200 and "API key access" in page.text
    assert 'action="/dashboard/logout"' not in page.text
    assert client.get("/api/v1/incidents", headers={"X-API-Key": "public-admin"}).status_code == 200


@pytest.mark.parametrize("operation", ["read", "logout-commit", "relogin-commit"])
def test_revocation_storage_failure_fails_closed_without_cookie_change(monkeypatch, operation):
    client = _client()
    token, csrf = _login(client)
    database = client.app.state.database
    original = database.session

    @contextmanager
    def unavailable():
        if operation == "read":
            raise OperationalError("redacted-test", {}, Exception("unavailable"))
        with original() as session:
            yield session
            raise OperationalError("redacted-test", {}, Exception("commit unavailable"))

    monkeypatch.setattr(database, "session", unavailable)
    if operation == "read":
        response = client.get("/dashboard/session")
    elif operation == "logout-commit":
        response = client.post(
            "/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False
        )
    else:
        response = client.post(
            "/dashboard/login", data={"api_key": "public-admin"}, follow_redirects=False
        )
    assert response.status_code == 503 and "set-cookie" not in response.headers
    assert client.cookies.get("agentops_session") == token
    # Independent API-key admission does not depend on the browser revocation DB.
    assert client.get("/metrics", headers={"X-API-Key": "public-admin"}).status_code == 200
    monkeypatch.setattr(database, "session", original)
    assert _count(client) == 0
    assert client.get("/dashboard/session").status_code == 200


def test_logout_keeps_secure_cookie_attributes_and_rejects_unsupported_body():
    client = _client(secure=True)
    client.base_url = "https://testserver"
    client.app.state.browser_origins = frozenset({"https://testserver"})
    client.headers["Origin"] = "https://testserver"
    token, csrf = _login(client)
    unsupported = client.post("/dashboard/logout", json={"csrf_token": csrf})
    assert unsupported.status_code == 415 and "set-cookie" not in unsupported.headers
    out = client.post("/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False)
    assert out.status_code == 303
    for attribute in ("Secure", "HttpOnly", "SameSite=strict", "Path=/", "Max-Age=0"):
        assert attribute in out.headers["set-cookie"]
    assert _count(client) == 1


def test_expired_or_malformed_cookie_logout_is_origin_checked_and_never_redirects_externally():
    client = _client()
    client.cookies.set("agentops_session", "malformed")
    blocked = client.post("/dashboard/logout", data={}, headers={"Origin": "null"})
    assert blocked.status_code == 403 and "set-cookie" not in blocked.headers
    out = client.post(
        "/dashboard/logout", data={"next": "https://attacker.invalid"}, follow_redirects=False
    )
    assert out.status_code == 303 and out.headers["location"] == "/dashboard/login"
    assert _count(client) == 0
