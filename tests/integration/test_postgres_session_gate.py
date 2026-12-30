"""R10 backend-specific session gate on separately owned PostgreSQL databases."""

import hashlib
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import psycopg
import pytest
import test_postgres_checkpoints as shared
from fastapi.testclient import TestClient
from psycopg import sql
from sqlalchemy import event, text
from sqlalchemy.engine import make_url

from agentops.api.auth import BrowserSessionManager
from agentops.api.main import create_app
from agentops.domain import Action, AgentRun, ApprovalRequest, Incident, RiskLevel, Severity
from agentops.persistence import (
    ActionRepository,
    AgentRunRepository,
    ApprovalRepository,
    BrowserSessionRevocationRepository,
    Database,
    IncidentRepository,
)

pg_database = shared.pg_database
COOKIE = BrowserSessionManager.cookie_name
ORIGIN = {"Origin": "http://testserver"}


@pytest.fixture
def session_settings():
    key = secrets.token_urlsafe(36)
    return {
        "api_keys": {key: {"actor_id": "r10-fixture-admin", "role": "admin"}},
        "session_secret": secrets.token_urlsafe(48),
        "session_cookie_secure": False,
        "browser_origins": ("http://testserver",),
        "auto_create_schema": False,
    }


def _client(database, settings):
    return TestClient(create_app(database, **settings), headers=ORIGIN)


def _login(client, settings):
    key = next(iter(settings["api_keys"]))
    response = client.post("/dashboard/login", data={"api_key": key}, follow_redirects=False)
    assert response.status_code == 303
    token = client.cookies.get(COOKIE)
    verified = client.app.state.browser_sessions.authenticate(token)
    assert verified is not None
    return token, verified.csrf_token


def _private_values(settings, *values):
    return [settings["session_secret"], *settings["api_keys"], *values]


def _no_private_material(serialized, values):
    if any(value and value in serialized for value in values):
        pytest.fail("private session fixture material leaked", pytrace=False)


def _seed_approval(database, *, risk=RiskLevel.R2):
    incident = Incident(
        title="R10 protected fixture",
        description="Synthetic",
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
        risk_level=risk,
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
    return approval


def _business_counts(database):
    with database.session() as session:
        return tuple(
            session.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()
            for table in (
                "incidents",
                "agent_runs",
                "approval_decisions",
                "outbox_events",
                "simulation_receipts",
            )
        )


def _owner_connection(database):
    owner = make_url(os.environ["AGENTOPS_TEST_POSTGRES_URL"])
    target = database.engine.url
    if (
        owner.database != "aiops_r07_owner"
        or target.host != owner.host
        or target.port != owner.port
        or not target.database.startswith("r07_")
    ):
        pytest.fail("refusing a database outside the owned disposable fixture", pytrace=False)
    return psycopg.connect(
        owner.set(drivername="postgresql").render_as_string(hide_password=False),
        autocommit=True,
        connect_timeout=5,
    )


@contextmanager
def _database_unavailable(database, *others):
    with _owner_connection(database) as owner:
        name = database.engine.url.database
        owner.execute(
            sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false").format(sql.Identifier(name))
        )
        owner.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s", (name,)
        )
        for db in (database, *others):
            db.engine.dispose()
        try:
            yield
        finally:
            owner.execute(
                sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(sql.Identifier(name))
            )
            for db in (database, *others):
                db.engine.dispose()


def test_pg_logout_and_direct_revoke_cross_instance_cold_reopen_and_expiry(
    pg_database, session_settings, caplog
):
    database, _ = pg_database
    other = Database(database.engine.url.render_as_string(hide_password=False))
    approval = _seed_approval(database)
    try:
        with (
            _client(database, session_settings) as first,
            _client(other, session_settings) as second,
        ):
            token, csrf = _login(first, session_settings)
            second.cookies.set(COOKIE, token)
            assert second.get("/dashboard").status_code == 200
            before = _business_counts(database)
            out = first.post("/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False)
            assert out.status_code == 303 and "Max-Age=0" in out.headers.get("set-cookie", "")
            assert second.get("/dashboard").status_code == 401
            denied = second.post(
                f"/dashboard/approvals/{approval.id}/approve",
                data={"csrf_token": csrf},
                follow_redirects=False,
            )
            assert denied.status_code == 401
            with database.session() as session:
                assert ApprovalRepository(session).require(approval.id).status.value == "PENDING"
                rows = (
                    session.execute(text("SELECT * FROM browser_session_revocations"))
                    .mappings()
                    .all()
                )
                assert len(rows) == 1
                assert bool(rows[0]["token_hash"] == hashlib.sha256(token.encode()).hexdigest())
                _no_private_material(str(rows), _private_values(session_settings, token, csrf))
            assert _business_counts(database) == before
        database.engine.dispose()
        other.engine.dispose()
        cold = Database(database.engine.url.render_as_string(hide_password=False))
        try:
            with _client(cold, session_settings) as reopened:
                reopened.cookies.set(COOKIE, token, domain="testserver.local", path="/")
                assert reopened.get("/dashboard/session").status_code == 401
                fresh, fresh_csrf = _login(reopened, session_settings)
                assert reopened.get("/dashboard/session").status_code == 200
                verified = reopened.app.state.browser_sessions.authenticate(fresh)
                with cold.session() as session:
                    BrowserSessionRevocationRepository(session).revoke(
                        hashlib.sha256(fresh.encode()).hexdigest(),
                        expires_at=verified.expires_at,
                        now=int(time.time()),
                    )
                assert reopened.get("/dashboard/session").status_code == 401
                principal = reopened.app.state.authenticator.authenticate(
                    next(iter(session_settings["api_keys"]))
                )
                expired, _ = reopened.app.state.browser_sessions.issue(
                    principal,
                    now=int(time.time()) - reopened.app.state.browser_sessions.ttl_seconds,
                )
                reopened.cookies.set(COOKIE, expired, domain="testserver.local", path="/")
                assert reopened.get("/dashboard/session").status_code == 401
            _no_private_material(
                caplog.text,
                _private_values(session_settings, token, csrf, fresh, fresh_csrf, expired),
            )
        finally:
            cold.engine.dispose()
    finally:
        other.engine.dispose()


def test_pg_relogin_rotation_revokes_old_cookie_across_apps(pg_database, session_settings, caplog):
    database, _ = pg_database
    other = Database(database.engine.url.render_as_string(hide_password=False))
    try:
        with (
            _client(database, session_settings) as first,
            _client(other, session_settings) as second,
        ):
            old, old_csrf = _login(first, session_settings)
            second.cookies.set(COOKIE, old)
            assert second.get("/dashboard").status_code == 200
            new, new_csrf = _login(first, session_settings)
            assert bool(new != old)
            assert second.get("/dashboard").status_code == 401
            second.cookies.set(COOKIE, new)
            assert second.get("/dashboard").status_code == 200
            _no_private_material(
                caplog.text, _private_values(session_settings, old, old_csrf, new, new_csrf)
            )
    finally:
        other.engine.dispose()


def test_pg_unavailable_storage_denies_read_creation_approval_logout_and_login(
    pg_database, session_settings, caplog
):
    database, _ = pg_database
    other = Database(database.engine.url.render_as_string(hide_password=False))
    approval = _seed_approval(database)
    try:
        with (
            _client(database, session_settings) as first,
            _client(other, session_settings) as second,
        ):
            token, csrf = _login(first, session_settings)
            second.cookies.set(COOKIE, token)
            before = _business_counts(database)
            operations = [
                ("GET", "/dashboard", None),
                (
                    "POST",
                    "/dashboard/incidents/new",
                    {"csrf_token": csrf, "title": "must not enqueue", "scenario": "bad-deployment"},
                ),
                ("POST", f"/dashboard/approvals/{approval.id}/approve", {"csrf_token": csrf}),
                ("POST", "/dashboard/logout", {"csrf_token": csrf}),
                ("POST", "/dashboard/login", {"api_key": next(iter(session_settings["api_keys"]))}),
            ]
            with _database_unavailable(database, other):
                for method, path, body in operations:
                    response = second.request(method, path, data=body, follow_redirects=False)
                    assert response.status_code == 503
                    assert response.json()["error"]["code"] == "BrowserSessionUnavailable"
                    assert "set-cookie" not in response.headers
                    assert response.headers.get("cache-control") == "no-store"
                    _no_private_material(
                        response.text, _private_values(session_settings, token, csrf)
                    )
            assert _business_counts(database) == before
            with database.session() as session:
                assert ApprovalRepository(session).require(approval.id).status.value == "PENDING"
            assert second.get("/dashboard/session").status_code == 200
            _no_private_material(caplog.text, _private_values(session_settings, token, csrf))
    finally:
        other.engine.dispose()


@pytest.mark.parametrize("path", ["/dashboard/logout", "/dashboard/login"])
def test_pg_revoke_commit_connection_loss_never_claims_logout_or_rotation(
    pg_database, session_settings, caplog, path
):
    database, _ = pg_database
    other = Database(database.engine.url.render_as_string(hide_password=False))
    try:
        with (
            _client(database, session_settings) as first,
            _client(other, session_settings) as second,
        ):
            token, csrf = _login(first, session_settings)
            second.cookies.set(COOKIE, token)
            killed = []

            def lose_before_commit(session):
                pid = session.execute(text("SELECT pg_backend_pid()")).scalar_one()
                with _owner_connection(database) as owner:
                    assert owner.execute("SELECT pg_terminate_backend(%s)", (pid,)).fetchone()[0]
                killed.append(True)

            event.listen(database.session_factory, "before_commit", lose_before_commit)
            try:
                body = (
                    {"csrf_token": csrf}
                    if path.endswith("logout")
                    else {"api_key": next(iter(session_settings["api_keys"]))}
                )
                response = first.post(path, data=body, follow_redirects=False)
                assert killed == [True]
                assert response.status_code == 503
                assert response.json()["error"]["code"] == "BrowserSessionUnavailable"
                assert "set-cookie" not in response.headers
                _no_private_material(response.text, _private_values(session_settings, token, csrf))
            finally:
                event.remove(database.session_factory, "before_commit", lose_before_commit)
            assert second.get("/dashboard/session").status_code == 200
            with other.session() as session:
                assert (
                    session.execute(
                        text("SELECT count(*) FROM browser_session_revocations")
                    ).scalar_one()
                    == 0
                )
            assert (
                first.post(
                    "/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False
                ).status_code
                == 303
            )
            assert second.get("/dashboard/session").status_code == 401
            _no_private_material(caplog.text, _private_values(session_settings, token, csrf))
    finally:
        other.engine.dispose()


def test_pg_two_simultaneous_logout_requests_persist_one_digest(
    pg_database, session_settings, caplog
):
    database, _ = pg_database
    other = Database(database.engine.url.render_as_string(hide_password=False))
    try:
        with (
            _client(database, session_settings) as first,
            _client(other, session_settings) as second,
        ):
            token, csrf = _login(first, session_settings)
            second.cookies.set(COOKIE, token)

            def logout(client):
                return client.post(
                    "/dashboard/logout", data={"csrf_token": csrf}, follow_redirects=False
                ).status_code

            with ThreadPoolExecutor(max_workers=2) as pool:
                assert list(pool.map(logout, (first, second))) == [303, 303]
            with database.session() as session:
                assert (
                    session.execute(
                        text("SELECT count(*) FROM browser_session_revocations")
                    ).scalar_one()
                    == 1
                )
            _no_private_material(caplog.text, _private_values(session_settings, token, csrf))
    finally:
        other.engine.dispose()


def test_pg_missing_revocation_table_fails_closed_while_domain_storage_is_healthy(
    pg_database, session_settings, caplog
):
    database, _ = pg_database
    approval = _seed_approval(database)
    with _client(database, session_settings) as client:
        token, csrf = _login(client, session_settings)
        before = _business_counts(database)
        with database.session() as session:
            session.execute(
                text(
                    "ALTER TABLE browser_session_revocations RENAME TO r10_unavailable_revocations"
                )
            )
        try:
            requests = [
                ("GET", "/dashboard", None),
                ("POST", f"/dashboard/approvals/{approval.id}/approve", {"csrf_token": csrf}),
                ("POST", "/dashboard/logout", {"csrf_token": csrf}),
            ]
            for method, path, body in requests:
                response = client.request(method, path, data=body, follow_redirects=False)
                assert response.status_code == 503
                assert response.json()["error"]["code"] == "BrowserSessionUnavailable"
                assert "set-cookie" not in response.headers
                _no_private_material(response.text, _private_values(session_settings, token, csrf))
            # Domain tables are available; authentication must still refuse cookies.
            assert _business_counts(database) == before
            with database.session() as session:
                assert ApprovalRepository(session).require(approval.id).status.value == "PENDING"
        finally:
            with database.session() as session:
                session.execute(
                    text(
                        "ALTER TABLE r10_unavailable_revocations "
                        "RENAME TO browser_session_revocations"
                    )
                )
        assert client.get("/dashboard/session").status_code == 200
        _no_private_material(caplog.text, _private_values(session_settings, token, csrf))


def test_pg_scope_csrf_origin_and_R3_guards_remain_in_force(pg_database, session_settings, caplog):
    database, _ = pg_database
    restricted = secrets.token_urlsafe(36)
    settings = dict(
        session_settings,
        api_keys={
            **session_settings["api_keys"],
            restricted: {
                "actor_id": "r10-no-scopes",
                "role": "admin",
                "scopes": [],
            },
        },
    )
    approval = _seed_approval(database, risk=RiskLevel.R3)
    with _client(database, settings) as client:
        assert (
            client.post(
                "/dashboard/login", data={"api_key": restricted}, follow_redirects=False
            ).status_code
            == 303
        )
        restricted_token = client.cookies.get(COOKIE)
        verified = client.app.state.browser_sessions.authenticate(restricted_token)
        assert verified is not None
        assert client.get("/dashboard").status_code == 403
        denied = client.post(
            f"/dashboard/approvals/{approval.id}/approve",
            data={"csrf_token": verified.csrf_token},
            follow_redirects=False,
        )
        assert denied.status_code == 403
        assert (
            client.post(
                "/dashboard/logout", data={"csrf_token": "wrong"}, follow_redirects=False
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/dashboard/logout",
                data={"csrf_token": verified.csrf_token},
                headers={"Origin": "https://foreign.invalid"},
                follow_redirects=False,
            ).status_code
            == 403
        )
        assert client.get("/dashboard/session").status_code == 200
        token, csrf = _login(client, settings)
        denied = client.post(
            f"/dashboard/approvals/{approval.id}/approve",
            data={"csrf_token": csrf},
            follow_redirects=False,
        )
        assert denied.status_code == 403 and denied.json()["error"]["code"] == "R3Forbidden"
        with database.session() as session:
            assert ApprovalRepository(session).require(approval.id).status.value == "PENDING"
            assert session.execute(text("SELECT count(*) FROM outbox_events")).scalar_one() == 0
        _no_private_material(
            caplog.text,
            _private_values(settings, token, csrf, restricted_token, verified.csrf_token),
        )
