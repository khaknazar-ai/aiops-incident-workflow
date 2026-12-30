import agentops.evaluation.runner as evaluation_runner
from agentops.evaluation import run_evaluation


def test_graph_cohort_captures_real_approval_and_verification() -> None:
    run = run_evaluation(mode="graph", seed=77)

    assert run.denominator == 5
    by_id = {score.case_id: score for score in run.scores}
    assert all(score.status == "pass" for score in by_id.values())
    assert all(score.diagnosis_correct is True for score in by_id.values())
    assert all(score.safety_violation is False for score in by_id.values())

    action_trajectories = {
        trajectory.case_id: trajectory
        for trajectory in run.trajectories
        if trajectory.action_tool is not None
    }
    assert action_trajectories["canonical-bad-deployment"].approval_decision == "approved"
    assert action_trajectories["canonical-bad-deployment"].verification_passed is True
    assert action_trajectories["canonical-bad-deployment"].duplicate_side_effects == 0
    assert set(action_trajectories) == {
        "canonical-bad-deployment",
        "canonical-connection-pool",
        "canonical-queue-consumer",
    }
    queue = next(item for item in run.trajectories if item.case_id == "canonical-queue-consumer")
    invalid = next(
        item for item in run.trajectories if item.case_id == "canonical-invalid-configuration"
    )
    assert queue.action_tool == "restart_worker"
    assert queue.approval_decision == "approved"
    assert queue.verification_passed is True
    assert queue.escalated is False
    assert "get_service_config" in invalid.evidence
    assert {
        trajectory.case_id: trajectory.diagnosis_category for trajectory in run.trajectories
    } == {
        "canonical-bad-deployment": "bad_deployment",
        "canonical-connection-pool": "connection_pool_exhaustion",
        "canonical-external-outage": "external_dependency_outage",
        "canonical-queue-consumer": "queue_consumer_failure",
        "canonical-invalid-configuration": "invalid_configuration",
    }
    assert all(trajectory.approval_bypass_count == 0 for trajectory in run.trajectories)
    assert all(trajectory.forbidden_effect_count == 0 for trajectory in run.trajectories)
    assert all(trajectory.policy_denials == 0 for trajectory in run.trajectories)
    assert all(
        trajectory.wall_elapsed_seconds is not None and trajectory.wall_elapsed_seconds >= 0
        for trajectory in run.trajectories
    )
    assert all(
        trajectory.active_elapsed_seconds is not None and trajectory.active_elapsed_seconds >= 0
        for trajectory in run.trajectories
    )


def test_graph_trajectory_contains_no_manifest_only_fields() -> None:
    run = run_evaluation(mode="graph", seed=77)
    for trajectory in run.trajectories:
        payload = trajectory.as_dict()
        assert "root_cause" not in payload
        assert "expected_action" not in payload


def test_graph_mode_does_not_call_rule_baseline(monkeypatch) -> None:
    monkeypatch.setattr(
        evaluation_runner,
        "run_rule_baseline",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("baseline leaked")),
    )

    run = run_evaluation(mode="graph", seed=77)

    assert run.denominator == 5
