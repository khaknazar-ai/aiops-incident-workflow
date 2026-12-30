from __future__ import annotations

import pytest
from sqlalchemy.engine import make_url

from agentops.database_config import DEFAULT_DATABASE_URL, database_url_from_environment


def test_database_url_defaults_to_local_sqlite() -> None:
    assert database_url_from_environment({}) == DEFAULT_DATABASE_URL


def test_explicit_database_url_takes_precedence() -> None:
    assert (
        database_url_from_environment(
            {
                "AGENTOPS_DATABASE_URL": "sqlite+pysqlite:///:memory:",
                "AGENTOPS_DATABASE_PASSWORD": "ignored",
            }
        )
        == "sqlite+pysqlite:///:memory:"
    )


def test_component_password_is_url_encoded_without_changing_secret() -> None:
    password = "p@ss:word/a?x#z%"
    rendered = database_url_from_environment(
        {
            "AGENTOPS_DATABASE_PASSWORD": password,
            "AGENTOPS_DATABASE_HOST": "postgres",
            "AGENTOPS_DATABASE_PORT": "5432",
            "AGENTOPS_DATABASE_USER": "agentops",
            "AGENTOPS_DATABASE_NAME": "agentops",
        }
    )

    parsed = make_url(rendered)
    assert parsed.password == password
    assert parsed.host == "postgres"
    assert parsed.port == 5432
    assert "p@ss:word" not in rendered


@pytest.mark.parametrize("port", ["not-a-port", "0", "65536"])
def test_invalid_database_port_is_rejected(port: str) -> None:
    with pytest.raises(ValueError, match="AGENTOPS_DATABASE_PORT"):
        database_url_from_environment(
            {"AGENTOPS_DATABASE_PASSWORD": "secret", "AGENTOPS_DATABASE_PORT": port}
        )
