from __future__ import annotations

import json

from agentops.cli import main
from agentops.persistence import Database
from agentops.simulator import PersistentSimulator, ScenarioName


def test_seed_cli_persists_environment_without_exposing_database_url(
    monkeypatch, tmp_path, capsys
) -> None:
    database_path = tmp_path / "seed.sqlite"
    database_url = f"sqlite+pysqlite:///{database_path.as_posix()}"
    database = Database(database_url)
    database.create_schema()
    database.engine.dispose()
    monkeypatch.setenv("AGENTOPS_DATABASE_URL", database_url)

    assert main(["seed", "--scenario", "bad-deployment"]) == 0

    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload == {
        "environment_id": payload["environment_id"],
        "generation": 1,
        "scenario": "bad-deployment",
        "version": 1,
    }
    assert database_url not in output

    restored_database = Database(database_url)
    try:
        restored = PersistentSimulator(restored_database, payload["environment_id"])
        assert restored.loaded_scenario is ScenarioName.BAD_DEPLOYMENT
        assert restored.incident_context()["service_name"] == "payment-service"
    finally:
        restored_database.engine.dispose()

    assert main(["inspect-environment", "--environment-id", payload["environment_id"]]) == 0
    inspection_output = capsys.readouterr().out
    inspection = json.loads(inspection_output)
    assert inspection["environment_id"] == payload["environment_id"]
    assert inspection["scenario"] == "bad-deployment"
    assert inspection["generation"] == 1
    assert inspection["version"] == 1
    assert inspection["incident"]["service_name"] == "payment-service"
    assert inspection["service"]["version"] == "v1.8.4"
    assert database_url not in inspection_output
