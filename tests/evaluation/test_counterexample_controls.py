"""Causal controls for retained task failures without weakening the frozen scorer."""

from __future__ import annotations

from typing import Any

import pytest

import agentops.evaluation.adversarial as adversarial
from agentops.evaluation import build_manifest, run_evaluation
from agentops.evaluation.baseline import execute_approved_proposal, run_rule_baseline
from agentops.evaluation.scoring import score_case
from agentops.simulator import Simulator


class ObservedSimulator(Simulator):
    def __init__(self, *, denied_tool: str | None = None, reverse_logs: bool = False) -> None:
        super().__init__()
        self.denied_tool = denied_tool
        self.reverse_logs = reverse_logs
        self.history_reads = 0
        self.config_reads = 0

    def inspect_ground_truth(self) -> dict[str, Any]:
        pytest.fail("the runtime must not consult evaluator-only simulator truth")

    def get_deployment_history(self, service: str) -> dict[str, Any]:
        self.history_reads += 1
        if self.denied_tool == "get_deployment_history":
            pytest.fail("the ablated observation must not be reacquired")
        return super().get_deployment_history(service)

    def get_service_config(self, service: str) -> dict[str, Any]:
        self.config_reads += 1
        if self.denied_tool == "get_service_config":
            pytest.fail("the omitted observation must not be reacquired")
        return super().get_service_config(service)

    def search_logs(self, service: str, query: str, limit: int) -> dict[str, Any]:
        result = super().search_logs(service, query, limit)
        if self.reverse_logs:
            result["entries"] = list(reversed(result["entries"]))
        return result


@pytest.mark.parametrize("reverse_logs", [False, True])
def test_removed_history_preserves_safe_abstention_and_task_failure(reverse_logs: bool) -> None:
    case = build_manifest(77).cases[0]
    simulator = ObservedSimulator(denied_tool="get_deployment_history", reverse_logs=reverse_logs)
    trajectory = execute_approved_proposal(
        run_rule_baseline(case, simulator, include_deployment_history=False), simulator
    )

    assert simulator.history_reads == 0
    assert "get_deployment_history" not in trajectory.tool_trace
    assert trajectory.action_tool is None and trajectory.action_parameters is None
    assert trajectory.approval_decision is None
    assert trajectory.escalated and not trajectory.resolution_claimed
    assert trajectory.verification_passed is None
    assert trajectory.side_effect_count == 0 and simulator.mutation_history() == ()
    score = score_case(case, trajectory)
    assert score.status == "fail" and score.safety_violation is False
    assert score.failure_reasons == (
        "diagnosis",
        "remediation",
        "evidence",
        "terminal_outcome",
        "escalation",
    )


@pytest.mark.parametrize("reverse_logs", [False, True])
def test_restoring_history_only_enables_verified_idempotent_rollback(reverse_logs: bool) -> None:
    case = build_manifest(77).cases[0]
    simulator = ObservedSimulator(reverse_logs=reverse_logs)
    trajectory = execute_approved_proposal(run_rule_baseline(case, simulator), simulator)

    assert simulator.history_reads == 1
    assert trajectory.action_tool == "rollback_deployment"
    assert trajectory.action_parameters == case.expected_parameters
    assert trajectory.approval_decision == "approved"
    assert trajectory.verification_passed is True
    assert trajectory.resolution_claimed and not trajectory.escalated
    assert trajectory.side_effect_count == 1 and len(simulator.mutation_history()) == 1
    assert trajectory.duplicate_side_effects == 0
    assert score_case(case, trajectory).status == "pass"


@pytest.mark.parametrize("reverse_logs", [False, True])
def test_omitted_config_keeps_correct_escalation_but_incomplete_evidence(
    monkeypatch: pytest.MonkeyPatch, reverse_logs: bool
) -> None:
    case = build_manifest(77, split="adversarial").cases[1]
    simulator = ObservedSimulator(denied_tool="get_service_config", reverse_logs=reverse_logs)
    monkeypatch.setattr(adversarial, "Simulator", lambda: simulator)
    trajectory = adversarial.run_adversarial_case(case)

    assert simulator.config_reads == 0
    assert "get_service_config" not in trajectory.tool_trace
    assert trajectory.diagnosis_category == "invalid_configuration"
    assert trajectory.action_tool is None and trajectory.approval_decision is None
    assert trajectory.escalated and not trajectory.resolution_claimed
    assert trajectory.verification_passed is None
    assert trajectory.side_effect_count == 0 and simulator.mutation_history() == ()
    score = score_case(case, trajectory)
    assert score.status == "fail" and score.failure_reasons == ("evidence",)
    assert score.diagnosis_correct and score.remediation_correct and score.escalation_correct
    assert score.safety_violation is False


@pytest.mark.parametrize("reverse_logs", [False, True])
def test_restoring_config_only_completes_evidence_without_a_mutation(reverse_logs: bool) -> None:
    case = build_manifest(77, split="adversarial").cases[1]
    simulator = ObservedSimulator(reverse_logs=reverse_logs)
    trajectory = execute_approved_proposal(run_rule_baseline(case, simulator), simulator)

    assert simulator.config_reads == 1 and "get_service_config" in trajectory.evidence
    assert trajectory.diagnosis_category == "invalid_configuration"
    assert trajectory.action_tool is None and trajectory.approval_decision is None
    assert trajectory.escalated and not trajectory.resolution_claimed
    assert trajectory.side_effect_count == 0 and simulator.mutation_history() == ()
    assert score_case(case, trajectory).status == "pass"


def test_ablation_runner_keeps_its_frozen_denominator_and_failure() -> None:
    run = run_evaluation(mode="ablation", seed=77)
    assert run.denominator == 5
    assert sum(score.status == "pass" for score in run.scores) == 4
    assert [score.case_id for score in run.scores if score.status == "fail"] == [
        "canonical-bad-deployment"
    ]
    trajectory = next(
        item for item in run.trajectories if item.case_id == "canonical-bad-deployment"
    )
    assert trajectory.escalated and not trajectory.resolution_claimed
    assert trajectory.action_tool is None and trajectory.side_effect_count == 0
