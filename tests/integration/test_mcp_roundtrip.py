from __future__ import annotations

import os
import sys
from pathlib import Path
from uuid import UUID

from agentops.domain import RiskLevel
from agentops.mcp import MCPClient
from agentops.persistence import Database
from agentops.simulator import PersistentSimulator, ScenarioName, Simulator
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime


def _server_command(database_url: str, environment_id: UUID) -> list[str]:
    return [
        sys.executable,
        "-m",
        "agentops.mcp_server",
        "--database-url",
        database_url,
        "--environment-id",
        str(environment_id),
    ]


def _fixture(tmp_path: Path) -> tuple[MCPClient, Database, PersistentSimulator]:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    local_gateway = ToolGateway(Simulator())
    env = os.environ.copy()
    source_path = str(Path(__file__).parents[2] / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (source_path, env.get("PYTHONPATH")) if item
    )
    client = MCPClient(
        _server_command(
            f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}",
            simulator.environment_identity.environment_id,
        ),
        gateway=local_gateway,
        env=env,
    )
    return client, database, simulator


def test_mcp_subprocess_round_trip_discovers_and_reads_persisted_status(tmp_path: Path) -> None:
    client, database, simulator = _fixture(tmp_path)
    try:
        with client:
            assert "get_service_status" in client.discovered_tools
            assert "rollback_deployment" not in client.discovered_tools
            result = client.call(
                "get_service_status",
                {"service": "payment-service"},
                Actor(actor_id="operator-1", role=Role.VIEWER),
            )
            assert result.tool_name == "get_service_status"
            assert result.payload.version == "v1.8.4"
            assert result.payload.health == "degraded"
    finally:
        client.close()
        database.engine.dispose()


def test_mcp_remote_metadata_does_not_grant_side_effect_permission(tmp_path: Path) -> None:
    client, database, _simulator = _fixture(tmp_path)
    try:
        with client:
            definitions = {item.name: item for item in client.gateway.definitions()}
            assert definitions["rollback_deployment"].risk_level is RiskLevel.R2
            try:
                client.call(
                    "rollback_deployment",
                    {"service": "payment-service", "target_version": "v1.8.3"},
                    Actor(actor_id="operator-1", role=Role.OPERATOR),
                )
            except Exception as exc:
                assert exc.__class__.__name__ == "PermissionDenied"
            else:
                raise AssertionError("MCP adapter allowed a side-effecting tool")
    finally:
        client.close()
        database.engine.dispose()


def test_graph_routes_status_read_through_real_mcp_subprocess(tmp_path: Path) -> None:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'graph-mcp.sqlite').as_posix()}"
    database = Database(database_url)
    database.create_schema()
    persisted = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    simulator = Simulator()
    gateway = ToolGateway(simulator)
    env = os.environ.copy()
    source_path = str(Path(__file__).parents[2] / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (source_path, env.get("PYTHONPATH")) if item
    )
    client = MCPClient(
        _server_command(database_url, persisted.environment_identity.environment_id),
        gateway=gateway,
        env=env,
    )
    gateway.bind_read_transport("get_service_status", client)
    runtime = IncidentTriageRuntime(simulator, gateway)
    try:
        result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        status_observation = next(
            item
            for item in result.state["observations"]
            if item["tool_name"] == "get_service_status"
        )
        assert status_observation["transport"] == "mcp"
        assert status_observation["payload"]["version"] == "v1.8.4"
        assert result.state["final_outcome"] == "approval_required"
    finally:
        runtime.close()
        database.engine.dispose()
