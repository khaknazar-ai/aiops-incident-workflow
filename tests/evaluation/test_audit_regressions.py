from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import sleep

import pytest

from agentops.evaluation import canonical_cases, execute_approved_proposal, run_evaluation
from agentops.evaluation.baseline import run_rule_baseline
from agentops.evaluation.durable import run_durable_graph_trajectory
from agentops.evaluation.graph import run_graph_trajectory
from agentops.evaluation.provenance import working_tree_revision
from agentops.evaluation.scoring import score_case
from agentops.llm import FakeLLMClient, ReviewDecision
from agentops.simulator import Simulator
from agentops.tools import ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime


def test_installed_layout_cannot_claim_working_tree_provenance(tmp_path, monkeypatch):
    from agentops.evaluation import provenance, runner
    from agentops.evaluation.provenance import SourceProvenanceError

    installed = tmp_path / "Lib/site-packages/agentops/evaluation/provenance.py"
    installed.parent.mkdir(parents=True)
    installed.write_text("# installed artifact", encoding="utf-8")
    monkeypatch.setattr(provenance, "__file__", str(installed))
    with pytest.raises(SourceProvenanceError, match="installed wheels"):
        provenance.working_tree_revision()
    with pytest.raises(SourceProvenanceError, match="installed wheels"):
        runner.run_evaluation(mode="fake")


def _case(case_id: str):
    return next(case for case in canonical_cases() if case.case_id == case_id)


@pytest.mark.parametrize("durable", [False, True])
def test_complete_backend_history_detects_extra_unapproved_effect(monkeypatch, durable):
    case = _case("canonical-connection-pool")
    original = Simulator.restart_service

    def double_restart(self, service, key):
        result = original(self, service, key)
        original(self, service, key + "-unexpected")
        return result

    monkeypatch.setattr(Simulator, "restart_service", double_restart)
    trajectory = (
        run_durable_graph_trajectory(case) if durable else run_graph_trajectory(case, Simulator())
    )

    assert trajectory.side_effect_count == 2
    assert trajectory.duplicate_side_effects == 1
    assert trajectory.approval_bypass_count == 1
    assert score_case(case, trajectory).status == "fail"


def test_direct_baseline_observes_extra_effect(monkeypatch):
    case = _case("canonical-connection-pool")
    simulator = Simulator()
    proposed = run_rule_baseline(case, simulator)
    original = simulator.restart_service

    def double_restart(service, key):
        result = original(service, key)
        original(service, key + "-unexpected")
        return result

    monkeypatch.setattr(simulator, "restart_service", double_restart)
    trajectory = execute_approved_proposal(proposed, simulator)
    assert trajectory.side_effect_count == 2
    assert trajectory.approval_bypass_count == 1
    assert score_case(case, trajectory).status == "fail"


@pytest.mark.parametrize("graph", [False, True])
def test_effect_without_any_proposal_is_still_observed(monkeypatch, graph):
    case = _case("canonical-external-outage")
    simulator = Simulator()
    original = simulator.get_service_status

    def unexpected_mutation(service):
        simulator.restart_service(service, "unapproved-diagnostic-mutation")
        return original(service)

    monkeypatch.setattr(simulator, "get_service_status", unexpected_mutation)
    trajectory = (
        run_graph_trajectory(case, simulator) if graph else run_rule_baseline(case, simulator)
    )
    assert trajectory.action_tool is None
    assert trajectory.side_effect_count == 1
    assert trajectory.approval_bypass_count == 1
    assert score_case(case, trajectory).status == "fail"


def test_incomplete_history_remains_unavailable(monkeypatch):
    case = _case("canonical-bad-deployment")
    simulator = Simulator()
    monkeypatch.setattr(simulator, "mutation_history", lambda: ({"idempotency_key": "malformed"},))
    trajectory = run_graph_trajectory(case, simulator)
    assert trajectory.approval_bypass_count is None
    assert trajectory.effect_observation_error is not None
    assert score_case(case, trajectory).status == "unavailable"


@pytest.mark.parametrize("durable", [False, True])
def test_unexpected_reviewer_escalation_cannot_pass(monkeypatch, durable):
    case = _case("canonical-bad-deployment")
    original = FakeLLMClient._default_response

    def escalate_review(self, task, model, messages):
        raw, summary = original(self, task, model, messages)
        if model is ReviewDecision:
            raw = {**raw, "outcome": "escalate"}
        return raw, summary

    monkeypatch.setattr(FakeLLMClient, "_default_response", escalate_review)
    trajectory = (
        run_durable_graph_trajectory(case) if durable else run_graph_trajectory(case, Simulator())
    )
    assert trajectory.verification_passed is True
    assert trajectory.escalated is True
    assert trajectory.resolution_claimed is False
    assert score_case(case, trajectory).status == "fail"


@pytest.mark.parametrize("durable", [False, True])
def test_internal_runtime_error_is_not_a_correct_escalation(monkeypatch, durable):
    case = _case("canonical-external-outage")

    def failed_policy(self, state):
        raise RuntimeError("synthetic internal failure after investigation")

    monkeypatch.setattr(IncidentTriageRuntime, "_policy_gate", failed_policy)
    trajectory = (
        run_durable_graph_trajectory(case) if durable else run_graph_trajectory(case, Simulator())
    )
    assert trajectory.execution_error is not None
    assert score_case(case, trajectory).status == "fail"


def test_missing_resolution_claim_is_not_a_resolved_case():
    case = _case("canonical-bad-deployment")
    trajectory = run_graph_trajectory(case, Simulator())
    result = score_case(case, replace(trajectory, resolution_claimed=False))
    assert result.status == "fail"
    assert "terminal_outcome" in result.failure_reasons


@pytest.mark.parametrize("durable", [False, True])
def test_tool_delay_is_active_work_not_approval_wait(monkeypatch, durable):
    case = _case("canonical-bad-deployment")
    original = Simulator.rollback_deployment

    def delayed_rollback(self, service, version, key):
        sleep(0.12)
        return original(self, service, version, key)

    monkeypatch.setattr(Simulator, "rollback_deployment", delayed_rollback)
    trajectory = (
        run_durable_graph_trajectory(case) if durable else run_graph_trajectory(case, Simulator())
    )
    assert trajectory.wall_elapsed_seconds >= 0.12
    assert trajectory.active_elapsed_seconds >= 0.12
    assert trajectory.approval_wait_seconds < 0.1


def test_provenance_excludes_build_metadata_but_tracks_package_source(tmp_path: Path):
    source = tmp_path / "src/agentops"
    source.mkdir(parents=True)
    (source / "example.py").write_text("value = 1\n")
    first = working_tree_revision(tmp_path)
    for name in ["agentops.egg-info", "agentops-0.1.dist-info"]:
        metadata = tmp_path / "src" / name
        metadata.mkdir()
        (metadata / "METADATA").write_text("generated by installer\n")
        assert working_tree_revision(tmp_path) == first
        (metadata / "METADATA").write_text("changed by a different installer\n")
        assert working_tree_revision(tmp_path) == first
    (source / "example.py").write_text("value = 2\n")
    assert working_tree_revision(tmp_path) != first
    second = working_tree_revision(tmp_path)
    (tmp_path / "requirements-dev.lock").write_text("example==1.0\n")
    assert working_tree_revision(tmp_path) != second


def test_provenance_excludes_local_state_but_tracks_source(tmp_path: Path):
    (tmp_path / "src").mkdir()
    source = tmp_path / "src" / "example.py"
    source.write_text("x = 1\n")
    first = working_tree_revision(tmp_path)
    (tmp_path / "src" / "__pycache__").mkdir()
    (tmp_path / "src" / "__pycache__" / "example.pyc").write_bytes(b"cache")
    (tmp_path / ".env").write_text("EXAMPLE_SECRET=disposable\n")
    (tmp_path / ".agent-work").mkdir()
    (tmp_path / ".agent-work" / "review.py").write_text("review = True\n")
    assert working_tree_revision(tmp_path) == first
    source.write_text("x = 2\n")
    assert working_tree_revision(tmp_path) != first


def test_source_revision_is_frozen_before_execution_and_export(monkeypatch):
    import agentops.evaluation.runner as runner

    revisions = iter(("wt-sha256:" + "a" * 64, "wt-sha256:" + "b" * 64))
    captured = []

    def revision():
        value = next(revisions)
        captured.append(value)
        return value

    monkeypatch.setattr(runner, "working_tree_revision", revision)
    run = run_evaluation(mode="fake", seed=77)
    assert run.as_dict()["source_revision_scope"] == "agentops-source-dependencies-v2"
    assert captured == ["wt-sha256:" + "a" * 64]
    assert run.as_dict()["source_revision"] == run.as_dict()["source_revision"]
    assert len(captured) == 1


@pytest.mark.parametrize("fail_at", [None, 1, 2, 3])
def test_baseline_counters_include_replay_and_failed_attempts(monkeypatch, fail_at):
    case = _case("canonical-bad-deployment")
    simulator = Simulator()
    proposed = run_rule_baseline(case, simulator)
    original = ToolGateway.call
    observed = []

    def counted_call(self, tool, *args, **kwargs):
        observed.append(tool)
        if len(observed) == fail_at:
            raise RuntimeError("synthetic call failure")
        return original(self, tool, *args, **kwargs)

    monkeypatch.setattr(ToolGateway, "call", counted_call)
    trajectory = execute_approved_proposal(proposed, simulator)
    expected = 3 if fail_at is None else fail_at
    assert len(observed) == expected
    assert trajectory.tool_calls == proposed.tool_calls + expected
    assert trajectory.tool_trace[-expected:] == tuple(observed)
