"""Resource discovery agrees with the existing action precondition."""

from uuid import uuid4

import pytest

from agentops.domain import ApprovalRequest
from agentops.incident_instructions import incident_task_instructions
from agentops.simulator import Simulator
from agentops.tools import Actor, Role, ServiceStatusOutput, ToolExecutionError, ToolGateway


def test_public_capabilities_follow_resource_structure_and_preserve_refusal():
    actor = Actor(actor_id="capability-fixture", role=Role.OPERATOR)
    for scenario, alter_structure in (
        ("queue-backlog", False),
        ("connection-pool-exhaustion", False),
        ("queue-backlog", True),
        ("connection-pool-exhaustion", True),
    ):
        simulator = Simulator()
        simulator.load(scenario)
        service = simulator.incident_context()["service_name"]
        snapshot = simulator.snapshot()
        state = snapshot["services"][service]
        if alter_structure:
            if "processing_rate" in state["metrics"]:
                del state["metrics"]["processing_rate"]
            else:
                state["metrics"].update(
                    queue_depth=12.0,
                    incoming_rate=2.0,
                    processing_rate=1.0,
                    oldest_message_age_seconds=30.0,
                )
                state.update(queue_depth=12, incoming_rate=2.0, processing_rate=1.0)
        simulator = Simulator.from_snapshot(
            scenario=scenario, identity=simulator.environment_identity, snapshot=snapshot
        )
        gateway = ToolGateway(simulator)
        status = gateway.call("get_service_status", {"service": service}, actor).payload
        capabilities = status.capabilities
        assert "service_process" in capabilities
        supported = "managed_queue_worker" in capabilities
        assert supported == ((scenario == "queue-backlog") != alter_structure)
        # Legacy values are preserved; omission means unknown for older adapters.
        assert status.worker_running == state["worker_running"]
        legacy = status.model_dump(exclude={"capabilities"})
        assert ServiceStatusOutput.model_validate(legacy).capabilities is None
        approval = ApprovalRequest(
            action_id=uuid4(),
            run_id=uuid4(),
            tool_name="restart_worker",
            original_parameters={"service": service},
        )
        approval.decide(approved=True, decided_by="fixture-approver")
        before = simulator.snapshot()
        if supported:
            result = gateway.call(
                "restart_worker",
                {"service": service},
                actor,
                approval=approval,
                idempotency_key=str(uuid4()),
            )
            assert result.payload.changed is True
            assert simulator.get_service_status(service)["capabilities"] == capabilities
        else:
            with pytest.raises(ToolExecutionError, match="service has no managed queue worker"):
                gateway.call(
                    "restart_worker",
                    {"service": service},
                    actor,
                    approval=approval,
                    idempotency_key=str(uuid4()),
                )
            assert simulator.snapshot() == before
    catalog = incident_task_instructions("remediation_proposal")
    assert "Requires managed_queue_worker" in catalog
    assert "Requires service_process" in catalog
    assert "restart_worker" in catalog and "restart_service" in catalog
