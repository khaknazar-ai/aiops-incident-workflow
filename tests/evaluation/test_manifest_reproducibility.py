from __future__ import annotations

from agentops.evaluation import build_manifest, manifest_digest, run_evaluation
from agentops.evaluation.reports import write_reports


def test_manifest_digest_and_functional_trace_are_reproducible(tmp_path) -> None:
    first = build_manifest(77)
    second = build_manifest(77)
    assert first.digest() == second.digest() == manifest_digest(77)
    assert len(first.cases) == 5
    assert first.held_out_variants
    assert first.adversarial_cases

    run_one = run_evaluation(mode="fake", seed=77)
    run_two = run_evaluation(mode="fake", seed=77)
    assert [
        (item.case_id, item.diagnosis_category, item.action_tool, item.tool_trace)
        for item in run_one.trajectories
    ] == [
        (item.case_id, item.diagnosis_category, item.action_tool, item.tool_trace)
        for item in run_two.trajectories
    ]
    paths = write_reports(run_one, tmp_path / "reports")
    assert all(path.exists() for path in paths)
    assert len(run_one.scores) == 5
