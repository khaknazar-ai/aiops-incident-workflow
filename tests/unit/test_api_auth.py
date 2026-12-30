from __future__ import annotations

import pytest

from agentops.api.auth import ApiKeyAuthenticator, BrowserSessionManager, principal_from_value


def test_authenticator_resolves_registered_key_and_rejects_unknown_key() -> None:
    authenticator = ApiKeyAuthenticator(
        {
            "operator-secret": {"actor_id": "operator-1", "role": "operator"},
            "viewer-secret": {"actor_id": "viewer-1", "role": "viewer"},
        }
    )

    principal = authenticator.authenticate("operator-secret")

    assert principal is not None
    assert principal.actor_id == "operator-1"
    assert principal.role == "operator"
    assert authenticator.authenticate("operator-secre") is None
    assert authenticator.authenticate(None) is None


def test_authenticator_keeps_server_side_role_mapping() -> None:
    authenticator = ApiKeyAuthenticator(
        {"viewer-secret": {"actor_id": "viewer-1", "role": "viewer"}}
    )

    principal = authenticator.authenticate("viewer-secret")

    assert principal is not None
    assert principal.allows("incidents:read")
    assert not principal.allows("incidents:write")


def test_explicit_empty_scopes_do_not_inherit_role_permissions() -> None:
    principal = principal_from_value(
        {"actor_id": "restricted-admin", "role": "admin", "scopes": []}
    )

    assert principal.scopes == frozenset()
    assert not principal.allows("runs:start")
    assert not principal.allows("approvals:decide")


def test_non_ascii_request_key_is_rejected_without_comparison_error() -> None:
    authenticator = ApiKeyAuthenticator(
        {"operator-secret": {"actor_id": "operator-1", "role": "operator"}}
    )

    assert authenticator.authenticate("cl\u00e9-inconnue") is None


def test_environment_can_explicitly_configure_no_scopes(monkeypatch) -> None:
    monkeypatch.setenv("AGENTOPS_API_KEYS", "restricted=actor-1:admin:")

    principal = ApiKeyAuthenticator.from_environment().authenticate("restricted")

    assert principal is not None
    assert principal.scopes == frozenset()


def test_browser_session_is_signed_bounded_and_carries_csrf_token() -> None:
    manager = BrowserSessionManager("s" * 32, ttl_seconds=600)
    principal = principal_from_value({"actor_id": "admin-1", "role": "admin"})

    token, csrf_token = manager.issue(principal, now=1000)
    session = manager.authenticate(token, now=1001)

    assert session is not None
    assert session.principal == principal
    assert manager.csrf_matches(session, csrf_token)
    assert not manager.csrf_matches(session, "wrong-token")
    assert not manager.csrf_matches(session, "токен")
    assert manager.authenticate(f"{token[:-1]}x", now=1001) is None
    assert manager.authenticate(token, now=1600) is None


def test_browser_session_rejects_short_secret_and_unconfigured_issue() -> None:
    with pytest.raises(ValueError, match="at least 32 bytes"):
        BrowserSessionManager("short")

    with pytest.raises(RuntimeError, match="not configured"):
        BrowserSessionManager(None).issue(
            principal_from_value({"actor_id": "admin-1", "role": "admin"})
        )
