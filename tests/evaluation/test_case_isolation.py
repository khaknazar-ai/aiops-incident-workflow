from __future__ import annotations

from agentops.evaluation import canonical_cases
from agentops.evaluation.baseline import run_rule_baseline
from agentops.simulator import Simulator


def test_each_case_gets_a_fresh_environment_and_no_truth_leaks_into_trace() -> None:
    cases = canonical_cases()
    first = Simulator()
    first.load(cases[0].scenario)
    before = first.snapshot()
    first.rollback_deployment("payment-service", "v1.8.3", "isolation-key")
    second = Simulator()
    second.load(cases[0].scenario)
    assert second.snapshot() == before

    for case in cases:
        simulator = Simulator()
        trajectory = run_rule_baseline(case, simulator)
        assert case.diagnosis_category not in trajectory.tool_trace
        assert "root_cause" not in trajectory.as_dict()
        assert "expected_action" not in trajectory.as_dict()
