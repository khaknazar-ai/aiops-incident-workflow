from pathlib import Path

from agentops.api.auth import BrowserSessionManager
from agentops.local_config import prepare_local_env


def test_preparation_preserves_existing_credentials_and_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    previous = (
        "# local\nAGENTOPS_POSTGRES_PASSWORD=existing\nAGENTOPS_API_KEYS=existing=admin:admin\n"
    )
    path.write_text(previous, encoding="utf-8")
    assert prepare_local_env(path) == ("AGENTOPS_SESSION_SECRET",)
    prepared = path.read_text(encoding="utf-8")
    assert prepared.startswith(previous)
    key = prepared.split("AGENTOPS_SESSION_SECRET=", 1)[1].strip()
    assert BrowserSessionManager(key).configured
    assert prepare_local_env(path) == ()
    assert path.read_text(encoding="utf-8") == prepared


def test_preparation_replaces_only_public_signing_default(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "AGENTOPS_API_KEYS=kept=admin:admin\nAGENTOPS_POSTGRES_PASSWORD=kept\n"
        'AGENTOPS_SESSION_SECRET="agentops-local-session-change-me-2026"\n',
        encoding="utf-8",
    )
    assert prepare_local_env(path) == ("AGENTOPS_SESSION_SECRET",)
    content = path.read_text(encoding="utf-8")
    assert "AGENTOPS_API_KEYS=kept=admin:admin" in content
    assert "AGENTOPS_POSTGRES_PASSWORD=kept" in content
    assert "agentops-local-session-change-me-2026" not in content
