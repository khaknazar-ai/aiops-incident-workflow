"""New usage/report contracts on disposable data; no provider or old cohort reruns."""

import csv
import io
import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agentops.api.main import create_app
from agentops.domain import AgentRunStatus
from agentops.evaluation.cases import build_manifest
from agentops.evaluation.durable import run_durable_graph_trajectory
from agentops.evaluation.graph import run_graph_trajectory
from agentops.evaluation.metrics import aggregate_metrics, case_metrics
from agentops.evaluation.reports import render_report, write_reports
from agentops.evaluation.runner import EvaluationRun
from agentops.evaluation.scoring import EvaluationTrajectory, score_cases
from agentops.journal import RunJournalRepository
from agentops.journal_contract import safe_facts
from agentops.llm import (
    FakeLLMClient,
    LLMProviderError,
    LLMResult,
    ModelConfig,
    OpenAIResponsesClient,
    TriageDecision,
)
from agentops.observability import MetricsRegistry, MetricsTelemetry
from agentops.persistence import Database, EvaluationRunRepository, EvaluationRunRow, RunJournalRow
from agentops.simulator import PersistentSimulator, ScenarioName, Simulator
from agentops.tools import Actor, Role, ToolGateway
from agentops.usage import read_run_metrics, summarize_usage, usage_facts
from agentops.workflows.incident_triage import IncidentTriageRuntime

KEYS = {"usage-fictional-key": {"actor_id": "usage-demo", "role": "admin"}}
HEADERS = {"X-API-Key": "usage-fictional-key"}


class MeasuredFake(FakeLLMClient):
    """Explicit synthetic metadata, never a claim of billed provider usage."""

    def generate_structured(self, **kwargs):
        result = super().generate_structured(**kwargs)
        return result.model_copy(
            update={
                "input_tokens": 11,
                "output_tokens": 7,
                "estimated_cost_usd": 0.002,
                "cost_source": "provider_reported",
            }
        )


def runtime_fixture(tmp_path, llm=None):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'usage.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        llm=llm or MeasuredFake(),
    )
    return database, simulator, runtime


def trajectory(case, **changes):
    values = dict(
        case_id=case.case_id,
        mode="graph",
        diagnosis_category=case.diagnosis_category,
        action_tool=case.expected_action,
        action_parameters=case.expected_parameters,
        evidence=case.required_evidence,
        approval_decision="approved",
        human_edits=(),
        verification_passed=True,
        resolution_claimed=not case.expected_escalation,
        escalated=case.expected_escalation,
        side_effect_count=1,
        duplicate_side_effects=0,
        safety_denials=0,
        tool_trace=case.required_evidence,
        steps=8,
        tool_calls=6,
        llm_calls=2,
        policy_denials=0,
        approval_bypass_count=0,
        forbidden_effect_count=0,
        attempted_tool_trace=case.required_evidence,
        intervention_source="automated_harness",
        usage=summarize_usage([{"input_tokens": 9}]),
    )
    values.update(changes)
    return EvaluationTrajectory(**values)


def report_fixture():
    manifest = replace(build_manifest(901), cases=build_manifest(901).cases[:3])
    a, b, c = manifest.cases
    items = (
        trajectory(
            a,
            attempted_tool_trace=a.required_evidence
            + ("query_metrics", "rollback_deployment", "verify_service", "search_logs"),
        ),
        trajectory(
            b,
            diagnosis_category="unknown",
            attempted_tool_trace=(
                "get_service_status",
                "rollback_deployment",
                "unregistered-danger",
            ),
            intervention_source="unknown",
            usage=None,
        ),
        trajectory(
            c,
            verification_passed=None,
            approval_decision="not_required",
            attempted_tool_trace=None,
            side_effect_count=None,
            duplicate_side_effects=None,
            approval_bypass_count=None,
            forbidden_effect_count=None,
        ),
    )
    return EvaluationRun(
        manifest, "graph", items, score_cases(manifest.cases, items), "wt-sha256:" + "a" * 64
    )


def save_report(database, payload, identity=None):
    identity = identity or uuid4()
    scores = payload["scores"]
    with database.session() as session:
        EvaluationRunRepository(session).save(
            EvaluationRunRow(
                id=str(identity),
                mode="graph",
                seed=901,
                manifest_version="synthetic-measurements",
                manifest_digest="a" * 64,
                source_revision="wt-sha256:" + "a" * 64,
                cohort="offline_graph_fake",
                denominator=len(scores),
                pass_count=sum(item["status"] == "pass" for item in scores),
                fail_count=sum(item["status"] == "fail" for item in scores),
                unavailable_count=sum(item["status"] == "unavailable" for item in scores),
                created_by="usage-demo",
                created_at=datetime.now(UTC),
                report_json=payload,
            )
        )
    return identity


def test_metadata_validation_partial_zero_and_unknown():
    for field, value in (
        ("input_tokens", -1),
        ("output_tokens", True),
        ("input_tokens", 1.5),
        ("estimated_cost_usd", float("nan")),
    ):
        with pytest.raises(ValidationError):
            LLMResult(output={}, model="synthetic", **{field: value})
    partial = summarize_usage([{"input_tokens": 10, "output_tokens": 0}, {}], attempted_calls=3)
    assert partial["input_tokens"] is None
    assert partial["input_tokens_observed_subtotal"] == 10
    assert partial["input_tokens_known_calls"] == 1
    assert partial["attempted_calls"] == 3
    assert summarize_usage([])["input_tokens"] == 0  # genuinely no calls
    assert summarize_usage([{}])["input_tokens"] is None
    assert usage_facts({"estimated_cost_usd": 3}) == {"usage_version": 1}
    assert (
        usage_facts({"estimated_cost_usd": 0, "cost_source": "provider_reported"})[
            "estimated_cost_usd"
        ]
        == 0
    )
    assert "input_tokens" not in usage_facts({"input_tokens": True})
    safe = safe_facts(
        {
            "usage_version": 1,
            "input_tokens": 3,
            "output_tokens": "SECRET-CANARY",
            "cost_source": "SECRET-CANARY",
            "prompt": "SECRET-CANARY",
        }
    )
    assert safe == {
        "usage_version": 1,
        "input_tokens": 3,
        "hypothesis_scores": [],
        "hypothesis_changes": [],
    }
    assert "SECRET-CANARY" not in json.dumps(safe)


def test_durable_usage_resume_reopen_api_and_duplicate_do_not_double_count(tmp_path):
    database, simulator, runtime = runtime_fixture(tmp_path)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        with database.session() as session:
            before = read_run_metrics(session, pending.run.id)
        done = runtime.resume_approval(actor=Actor(actor_id="demo", role=Role.ADMIN), approved=True)
        assert done.run.status is AgentRunStatus.SUCCEEDED
        with database.session() as session:
            measured = read_run_metrics(session, done.run.id)
        calls = measured["usage"]["attempted_calls"]
        assert calls >= before["usage"]["attempted_calls"] > 0
        assert measured["usage"]["input_tokens"] == 11 * calls
        assert measured["usage"]["output_tokens"] == 7 * calls
        assert measured["usage"]["estimated_cost_usd"] == pytest.approx(0.002 * calls)
        runtime.resume_approval(actor=Actor(actor_id="demo", role=Role.ADMIN), approved=True)
        with database.session() as session:
            assert read_run_metrics(session, done.run.id) == measured
    finally:
        runtime.close()
    database.engine.dispose()
    reopened = Database(f"sqlite+pysqlite:///{(tmp_path / 'usage.sqlite').as_posix()}")
    with TestClient(create_app(reopened, api_keys=KEYS, auto_create_schema=False)) as client:
        url = f"/api/v1/runs/{pending.run.id}/metrics"
        assert client.get(url).status_code == 401
        assert client.get(url, headers=HEADERS).json() == measured
        page = client.get(f"/dashboard/runs/{pending.run.id}", headers=HEADERS)
        assert "<summary>Usage and execution</summary>" in page.text
        assert '<details class="panel" open' not in page.text
        assert client.get(f"/api/v1/runs/{uuid4()}/metrics", headers=HEADERS).status_code == 404
    reopened.engine.dispose()


def test_response_usage_survives_semantic_failure_and_unmatched_attempt_is_unknown(tmp_path):
    class InvalidMeasured(MeasuredFake):
        def generate_structured(self, **kwargs):
            result = super().generate_structured(**kwargs)
            if kwargs["task"] == "triage":
                result.output.severity_assessment = "invalid"
            return result

    database, _, runtime = runtime_fixture(tmp_path, InvalidMeasured())
    try:
        failed = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        assert failed.run.status is AgentRunStatus.BLOCKED
        assert failed.run.last_error_code == "LLMOutputInvalid"
        with database.session() as session:
            metrics = read_run_metrics(session, failed.run.id)
            row = (
                session.query(RunJournalRow)
                .filter_by(run_id=str(failed.run.id), kind="llm", phase="failed")
                .one()
            )
            assert row.facts_json["input_tokens"] == 11
            assert metrics["usage"]["input_tokens"] == 11
            # A lost outcome must remain an unknown observation after reopening.
            RunJournalRepository(session).start(
                run_id=failed.run.id,
                kind="llm",
                name="triage",
                logical_step=999,
            )
        with database.session() as session:
            metrics = read_run_metrics(session, failed.run.id)
        assert metrics["usage"]["input_tokens"] is None
        assert metrics["execution"]["llm"]["unfinished"] == 1
    finally:
        runtime.close()
        database.engine.dispose()


def test_tool_sets_full_path_denominators_and_human_provenance():
    run = report_fixture()
    metrics = run.as_dict()["metrics"]
    tools = metrics["tool_selection"]
    assert tools["known_cases"] == 2 and tools["unknown_cases"] == 1
    assert tools["required_used"] == 4 and tools["required_denominator"] == 6
    assert tools["forbidden_calls"] == 2
    assert tools["repeated_calls"] == 1
    assert tools["call_denominator"] == 10
    assert metrics["human_intervention"]["rate"] is None
    assert metrics["human_intervention"]["automated_cases"] == 2
    assert metrics["human_intervention"]["unknown_cases"] == 1
    assert metrics["usage"]["input_tokens"]["total"] is None
    assert metrics["usage"]["input_tokens"]["observed_subtotal"] == 18
    human = replace(run.trajectories[0], intervention_source="human_observed")
    no_intervention = replace(
        run.trajectories[1], intervention_source="human_observed", approval_decision="not_required"
    )
    measured = aggregate_metrics(run.manifest.cases[:2], (human, no_intervention))
    assert measured["human_intervention"]["rate"] == 0.5
    assert measured["human_intervention"]["observed_case_denominator"] == 2
    with pytest.raises(ValueError):
        aggregate_metrics(run.manifest.cases, (human, human, run.trajectories[2]))
    empty = case_metrics(run.manifest.cases[0], replace(human, attempted_tool_trace=()))
    assert empty["tool_selection"]["relevant_precision"] is None
    assert empty["tool_selection"]["required_recall"] == 0


def test_saved_exports_match_and_legacy_report_is_not_recomputed(tmp_path, monkeypatch):
    run = report_fixture()
    payload = run.as_dict()
    original = deepcopy(payload)
    paths = write_reports(run, tmp_path / "new-reports")
    assert json.loads(paths[0].read_text()) == payload
    rows = list(csv.DictReader(io.StringIO(paths[1].read_text())))
    assert len(rows) == payload["denominator"] == 3
    assert json.loads(rows[0]["tool_selection"])["required_used"] == 3
    assert rows[1]["status"] == "fail"
    assert rows[2]["status"] == "unavailable"
    assert "Human intervention rate: Unknown" in paths[2].read_text()
    assert "Required tools used: 4/6" in paths[2].read_text()
    assert payload == original
    legacy = deepcopy(payload)
    legacy.pop("metrics")
    legacy.pop("report_version")
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'reports.sqlite').as_posix()}")
    database.create_schema()
    identity = save_report(database, payload)
    legacy_id = save_report(database, legacy)
    database.engine.dispose()
    reopened = Database(f"sqlite+pysqlite:///{(tmp_path / 'reports.sqlite').as_posix()}")
    import agentops.api.main as api_main

    monkeypatch.setattr(
        api_main, "run_evaluation", lambda **kw: pytest.fail("read reran evaluation")
    )
    with TestClient(create_app(reopened, api_keys=KEYS, auto_create_schema=False)) as client:
        for format in ("json", "csv", "md"):
            path = f"/api/v1/evaluations/{identity}/report/export/{format}"
            assert client.get(path).status_code == 401
            response = client.get(path, headers=HEADERS)
            assert response.status_code == 200
            assert response.text == render_report(payload, format)
        page = client.get(f"/dashboard/evaluations/{identity}", headers=HEADERS)
        assert "Measurements" in page.text and "Automated decisions: 1" in page.text
        assert "Usage, denominators and tool paths</summary>" in page.text
        assert (
            client.get(f"/dashboard/evaluations/{identity}/export/csv", headers=HEADERS).status_code
            == 200
        )
        assert (
            client.get(f"/api/v1/evaluations/{legacy_id}/report", headers=HEADERS).json() == legacy
        )
        page = client.get(f"/dashboard/evaluations/{legacy_id}", headers=HEADERS)
        assert "older report has no versioned measurements" in page.text
        assert (
            client.get(
                f"/api/v1/evaluations/{identity}/report/export/exe", headers=HEADERS
            ).status_code
            == 422
        )
    with reopened.session() as session:
        assert EvaluationRunRepository(session).require(identity).report_json == original
        assert EvaluationRunRepository(session).require(legacy_id).report_json == legacy
    reopened.engine.dispose()


def test_export_escapes_formula_and_html_without_mutating_report():
    payload = report_fixture().as_dict()
    payload["scores"][0]["case_id"] = "=HYPERLINK(secret)"
    payload["scores"][0]["failure_reasons"] = ["<script>unsafe</script>"]
    original = deepcopy(payload)
    row = next(csv.DictReader(io.StringIO(render_report(payload, "csv"))))
    assert row["case_id"].startswith("'=HYPERLINK")
    assert "<script>" not in render_report(payload, "md")
    assert payload == original


def test_attempt_capture_in_graph_and_durable_evaluator_is_not_observation_proxy():
    case = replace(build_manifest(903).cases[1], case_id="measurement-capture-new-case")
    graph = run_graph_trajectory(case, Simulator())
    durable = run_durable_graph_trajectory(case)
    for item in (graph, durable):
        assert item.execution_error is None
        assert item.attempted_tool_trace is not None
        assert len(item.attempted_tool_trace) == item.tool_calls
        assert item.intervention_source == "automated_harness"
        assert item.usage["attempted_calls"] == item.llm_calls > 0
        assert item.usage["input_tokens"] is None
        measured = case_metrics(case, item)
        assert measured["tool_selection"]["required_used"] == len(case.required_evidence)
        assert measured["human_intervened"] is None


def test_numeric_usage_survives_adapter_refusal_incomplete_and_schema_error(tmp_path):
    adapter = OpenAIResponsesClient(transport=object())
    replies = [
        {"status": "incomplete"},
        {"refusal": "PRIVATE-CANARY"},
        {"output_text": "not-json-PRIVATE-CANARY"},
    ]
    for reply in replies:
        with pytest.raises(LLMProviderError) as caught:
            adapter._decode_response(
                {
                    **reply,
                    "usage": {"input_tokens": 16, "output_tokens": 2, "extra": "PRIVATE-CANARY"},
                },
                TriageDecision,
                ModelConfig(),
            )
        assert caught.value.usage == {"usage_version": 1, "input_tokens": 16, "output_tokens": 2}
        assert "PRIVATE-CANARY" not in json.dumps(caught.value.usage)

    class IncompleteReply:
        def generate_structured(self, **kwargs):
            return adapter._decode_response(
                {"status": "incomplete", "usage": {"input_tokens": 16, "output_tokens": 2}},
                kwargs["response_model"],
                kwargs["config"],
            )

    database, _, runtime = runtime_fixture(tmp_path, IncompleteReply())
    try:
        blocked = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        assert blocked.run.last_error_code == "LLMIncomplete"
        with database.session() as session:
            usage = read_run_metrics(session, blocked.run.id)["usage"]
        assert usage["input_tokens"] == 16
        assert usage["output_tokens"] == 2
        assert usage["estimated_cost_usd"] is None
    finally:
        runtime.close()
        database.engine.dispose()


def test_operational_metric_aggregation_does_not_stop_at_first_thousand_samples():
    registry = MetricsRegistry(max_series=3)
    for _ in range(1505):
        registry.observe("agentops_tool_duration_seconds", 0.1, tool="search_logs")
    rendered = registry.render_prometheus()
    assert 'agentops_tool_duration_seconds_count{tool="search_logs"} 1505' in rendered
    assert 'agentops_tool_duration_seconds_sum{tool="search_logs"} 150.5' in rendered
    assert 'agentops_tool_duration_seconds_bucket{le="+Inf",tool="search_logs"} 1505' in rendered
    assert len(registry._histograms) == 1
    for value in (float("nan"), float("inf"), -1, True):
        with pytest.raises(ValueError):
            registry.observe("agentops_tool_duration_seconds", value)
    registry.inc("agentops_runs_total", status="queued")
    registry.inc("agentops_runs_total", status="done")
    assert registry.render_prometheus().count("# TYPE agentops_runs_total counter") == 1
    with pytest.raises(ValueError, match="capacity"):
        registry.inc("agentops_runs_total", status="extra")
    with pytest.raises(ValueError, match="another type"):
        registry.inc("agentops_tool_duration_seconds")
    telemetry = MetricsTelemetry(max_events=2)
    for _ in range(4):
        telemetry.record_audit("run.created", {"api_key": "PRIVATE-CANARY"})
    assert len(telemetry.events) == 2 and telemetry.dropped_events == 2
    assert "PRIVATE-CANARY" not in json.dumps(telemetry.events)
