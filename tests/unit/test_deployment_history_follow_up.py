"""A release diagnosis made without the deployment history gets one bounded extra read."""

import pytest

from agentops.domain import AgentRunStatus
from agentops.llm import FakeLLMClient, LLMOutputError
from agentops.persistence import Database
from agentops.simulator import PersistentSimulator, ScenarioName, Simulator
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime

HISTORY = "get_deployment_history"
PLAN = ["get_service_status", "get_service_config", "search_logs", "query_metrics"]


class ScriptedModel(FakeLLMClient):
    """Uses the fake provider but always reports one fixed diagnosis category."""

    def __init__(self, plan, category, reject_last=False, replace_choice=None):
        super().__init__(
            configured_responses={
                ("diagnostic_plan", "DiagnosticPlan"): [
                    {"steps": list(plan), "reasoning_summary": "Fixed plan"}
                ]
            }
        )
        self.category = category
        self.reject_last = reject_last
        self.replace_choice = replace_choice or {}

    def generate_structured(self, *, task, **kwargs):
        result = super().generate_structured(task=task, **kwargs)
        if task == "tool_selection":
            chosen = result.output.tool_name
            result.output.tool_name = self.replace_choice.get(chosen, chosen)
        if task == "hypothesis_update":
            output = result.output
            if self.reject_last and any(
                HISTORY in item.evidence_refs for item in output.hypotheses
            ):
                error = LLMOutputError("invalid output")
                error.attempts = 1
                raise error
            if output.hypotheses:
                output.hypotheses[0].category = self.category
            output.diagnosis.category = self.category
        return result


def run(plan, category, *, reject_last=False, replace_choice=None, **limits):
    simulator = Simulator()
    llm = ScriptedModel(plan, category, reject_last, replace_choice)
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, **limits)
    try:
        result = runtime.run_scenario("bad-deployment")
        reads = [item["tool_name"] for item in result.state["observations"]]
        if result.run.status is AgentRunStatus.WAITING_FOR_APPROVAL:
            assert simulator.mutation_history() == ()  # the extra read authorizes nothing
            result = runtime.resume_approval(
                actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
            )
    finally:
        runtime.close()
    return result, reads, [call["task"] for call in llm.calls], simulator


def test_release_diagnosis_without_history_reads_it_and_can_roll_back_within_the_limits():
    result, reads, tasks, simulator = run(PLAN, "bad_deployment")

    assert reads == [*PLAN, HISTORY]
    assert tasks.count("tool_selection") == len(PLAN)  # the extra read needs no model choice
    assert tasks.count("hypothesis_update") == len(PLAN) + 1  # the history is then assessed
    assert result.state["final_outcome"] == "resolved"
    assert result.state["proposed_action"]["tool_name"] == "rollback_deployment"
    assert result.state["step_count"] <= result.state["max_steps"] == 28
    assert len(simulator.mutation_history()) == 1


def test_history_is_not_read_twice_when_the_plan_already_contains_it():
    plan = ["get_service_status", HISTORY, "search_logs", "query_metrics"]
    _, reads, _, _ = run(plan, "bad_deployment")
    assert reads == plan


@pytest.mark.parametrize(
    "category",
    [
        "connection_pool_exhaustion",
        "external_dependency_outage",
        "queue_consumer_failure",
        "invalid_configuration",
        "unknown",
    ],
)
def test_other_diagnoses_get_no_extra_read(category):
    _, reads, _, _ = run(PLAN, category)
    assert reads == PLAN


def test_no_extra_read_when_the_steps_would_not_cover_the_action_and_its_review():
    _, reads, _, _ = run(PLAN, "bad_deployment", max_steps=27)
    assert reads == PLAN


def test_no_extra_read_when_the_model_calls_would_not_cover_the_final_review():
    # 10 calls up to the last planned update, then update, proposal and review.
    assert run(PLAN, "bad_deployment", max_llm_calls=13)[1] == [*PLAN, HISTORY]
    assert run(PLAN, "bad_deployment", max_llm_calls=12)[1] == PLAN


def test_history_that_was_planned_but_not_read_is_still_read():
    plan = ["get_service_status", HISTORY, "search_logs", "query_metrics"]
    _, reads, _, _ = run(plan, "bad_deployment", replace_choice={HISTORY: "get_service_config"})
    assert reads == ["get_service_status", "get_service_config", *plan[2:], HISTORY]


def test_invalid_answer_after_the_extra_read_escalates_without_an_action():
    result, reads, _, simulator = run(PLAN, "bad_deployment", reject_last=True)
    assert reads == [*PLAN, HISTORY]
    assert result.state["final_outcome"] == "escalated"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert "proposed_action" not in result.state
    assert simulator.mutation_history() == ()


def test_run_with_the_extra_read_resumes_from_a_durable_checkpoint(tmp_path):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    model = ScriptedModel(PLAN, "bad_deployment")

    def runtime():
        return IncidentTriageRuntime(
            simulator,
            ToolGateway(simulator, database=database),
            model,
            database=database,
            checkpoint_path=checkpoint_path,
        )

    first = runtime()
    try:
        waiting = first.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        assert waiting.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        assert [item["tool_name"] for item in waiting.state["observations"]] == [*PLAN, HISTORY]
    finally:
        first.close()

    second = runtime()
    try:
        result = second.resume_approval(
            run_id=waiting.run.id,
            actor=Actor(actor_id="approver", role=Role.APPROVER),
            approved=True,
        )
        assert result.state["final_outcome"] == "resolved"
        assert result.state["step_count"] == 28
        assert len(simulator.mutation_history()) == 1
    finally:
        second.close()
        database.engine.dispose()


class ProcessLoss(BaseException):
    pass


@pytest.mark.parametrize("lost_after_update", [4, 5])
def test_process_loss_around_the_extra_read_recovers_without_repeating_it(
    tmp_path, lost_after_update
):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    model = ScriptedModel(PLAN, "bad_deployment")
    commits = []

    def lose_process(point):
        if point == "after_hypothesis_commit":
            commits.append(point)
            if len(commits) == lost_after_update:
                raise ProcessLoss

    def runtime(fault_injector=None):
        return IncidentTriageRuntime(
            simulator,
            ToolGateway(simulator, database=database),
            model,
            database=database,
            checkpoint_path=tmp_path / "checkpoints.sqlite",
            fault_injector=fault_injector,
            lease_owner_id="worker",
            lease_ttl_seconds=60,
        )

    first = runtime(lose_process)
    try:
        with pytest.raises(ProcessLoss):
            first.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        run_id = first._run.id
        environment_id = first._run.environment_id
    finally:
        first.close()

    second = runtime()
    try:
        waiting = second.run_existing(run_id=run_id, environment_id=environment_id)
        assert waiting.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        assert [item["tool_name"] for item in waiting.state["observations"]] == [*PLAN, HISTORY]
        result = second.resume_approval(
            run_id=run_id, actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
        )
        assert result.state["final_outcome"] == "resolved"
        assert result.state["step_count"] == 28
        assert len(simulator.mutation_history()) == 1
    finally:
        second.close()
        database.engine.dispose()
