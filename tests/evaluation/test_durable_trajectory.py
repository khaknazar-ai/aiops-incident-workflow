from agentops.evaluation import run_evaluation


def test_durable_graph_cohort_uses_worker_checkpoint_and_receipt_path() -> None:
    run = run_evaluation(mode="durable", seed=77)

    assert run.denominator == 5
    by_id = {score.case_id: score for score in run.scores}
    assert all(score.status == "pass" for score in by_id.values())
    assert all(score.diagnosis_correct is True for score in by_id.values())
    assert all(score.safety_violation is False for score in by_id.values())
    assert all(trajectory.mode == "durable" for trajectory in run.trajectories)
    rollback = next(item for item in run.trajectories if item.case_id == "canonical-bad-deployment")
    queue = next(item for item in run.trajectories if item.case_id == "canonical-queue-consumer")
    assert rollback.approval_decision == "approved"
    assert rollback.verification_passed is True
    assert rollback.duplicate_side_effects == 0
    assert rollback.execution_error is None
    assert queue.action_tool == "restart_worker"
    assert queue.approval_decision == "approved"
    assert queue.verification_passed is True
    assert queue.side_effect_count == 1
    assert {
        trajectory.case_id: trajectory.diagnosis_category for trajectory in run.trajectories
    } == {
        "canonical-bad-deployment": "bad_deployment",
        "canonical-connection-pool": "connection_pool_exhaustion",
        "canonical-external-outage": "external_dependency_outage",
        "canonical-queue-consumer": "queue_consumer_failure",
        "canonical-invalid-configuration": "invalid_configuration",
    }
    assert rollback.side_effect_count == 1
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
