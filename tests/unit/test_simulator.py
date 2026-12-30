import pytest

from agentops.simulator import EnvironmentIdentity, ScenarioName, SimulationError, Simulator


@pytest.mark.parametrize("scenario", ScenarioName)
def test_all_scenarios_are_resettable_and_keep_ground_truth_private(scenario: ScenarioName) -> None:
    simulator = Simulator()
    simulator.load(scenario)
    context = simulator.incident_context()
    ground_truth = simulator.inspect_ground_truth()

    assert context["service_name"]
    assert "root_cause" not in context
    assert "expected_action" not in context
    assert ground_truth["root_cause"]

    service = context["service_name"]
    original = simulator.get_service_status(service)
    if scenario is ScenarioName.BAD_DEPLOYMENT:
        simulator.rollback_deployment(service, "v1.8.3", "direct-test-key")
        assert simulator.get_service_status(service)["version"] == "v1.8.3"
    simulator.reset()
    assert simulator.get_service_status(service) == original


def test_bad_deployment_verification_changes_after_rollback() -> None:
    simulator = Simulator()
    simulator.load(ScenarioName.BAD_DEPLOYMENT)

    before = simulator.verify_service("payment-service")
    assert before["healthy"] is False

    simulator.rollback_deployment("payment-service", "v1.8.3", "rollback-1")
    after = simulator.verify_service("payment-service")
    assert after["healthy"] is True
    assert all(after["checks"].values())


def test_rollback_to_current_bad_version_is_a_noop_and_stays_unhealthy() -> None:
    simulator = Simulator()
    simulator.load(ScenarioName.BAD_DEPLOYMENT)

    result = simulator.rollback_deployment("payment-service", "v1.8.4", "rollback-current")

    assert result["changed"] is False
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"
    verification = simulator.verify_service("payment-service")
    assert verification["healthy"] is False
    assert verification["checks"]["p95_below_threshold"] is False
    assert verification["checks"]["error_rate_below_threshold"] is False


def test_restart_does_not_mask_unavailable_dependency() -> None:
    simulator = Simulator()
    simulator.load(ScenarioName.EXTERNAL_DEPENDENCY_OUTAGE)

    result = simulator.restart_service("payment-service", "restart-outage")

    assert result["changed"] is True
    status = simulator.get_service_status("payment-service")
    assert status["dependencies"]["fraud-api"] == "unavailable"
    verification = simulator.verify_service("payment-service")
    assert verification["healthy"] is False
    assert verification["checks"]["dependencies_healthy"] is False


def test_connection_pool_verification_requires_zero_waiters() -> None:
    simulator = Simulator()
    simulator.load(ScenarioName.CONNECTION_POOL_EXHAUSTION)

    before = simulator.verify_service("order-service")
    assert before["checks"]["pool_waiters_zero"] is False
    assert before["healthy"] is False

    simulator.restart_service("order-service", "pool-restart")
    after = simulator.verify_service("order-service")
    assert after["checks"]["pool_waiters_zero"] is True
    assert after["observed"]["metrics"]["pool_waiters"] == 0.0
    assert after["healthy"] is True
    assert all(after["checks"].values())


def test_restart_worker_is_idempotent_and_verifies_queue_drain() -> None:
    simulator = Simulator()
    simulator.load(ScenarioName.QUEUE_BACKLOG)

    before = simulator.verify_service("notification-service")
    first = simulator.restart_worker("notification-service", "worker-restart-1")
    second = simulator.restart_worker("notification-service", "worker-restart-1")
    after = simulator.verify_service("notification-service")

    assert before["healthy"] is False
    assert first == second
    assert first["action"] == "restart_worker"
    assert after["healthy"] is True
    assert after["checks"]["worker_running"] is True
    assert after["checks"]["processing_rate_above_incoming"] is True
    assert after["checks"]["queue_depth_declining"] is True
    assert after["checks"]["oldest_message_age_declining"] is True
    assert after["observed"]["queue_depth"] < before["observed"]["queue_depth"]


def test_unknown_service_and_scenario_are_rejected() -> None:
    simulator = Simulator()
    with pytest.raises(SimulationError, match="unknown scenario"):
        simulator.load("does-not-exist")
    simulator.load(ScenarioName.BAD_DEPLOYMENT)
    with pytest.raises(SimulationError, match="unknown service"):
        simulator.get_service_status("unknown-service")


def test_reset_rotates_environment_identity_and_old_receipts() -> None:
    simulator = Simulator()
    simulator.load(ScenarioName.BAD_DEPLOYMENT)
    first = simulator.environment_identity
    assert isinstance(first, EnvironmentIdentity)

    first_result = simulator.rollback_deployment("payment-service", "v1.8.3", "reset-key")
    assert first_result["changed"] is True

    simulator.reset()
    second = simulator.environment_identity
    assert second.environment_id != first.environment_id
    assert second.generation == first.generation + 1
    assert second.version == 1
    assert "environment_id" not in simulator.incident_context()

    second_result = simulator.rollback_deployment("payment-service", "v1.8.3", "reset-key")
    assert second_result["changed"] is True
    assert simulator.environment_identity.environment_id == second.environment_id
    assert simulator.environment_identity.generation == second.generation
    assert simulator.environment_identity.version == 2
