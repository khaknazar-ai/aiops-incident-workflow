"""The last hypothesis answer gets one second try that names the broken rule."""

import json
from uuid import uuid4

import pytest

from agentops.domain import AgentRunStatus, utc_now
from agentops.llm import (
    ANSWER_RULES,
    FakeLLMClient,
    HypothesisUpdate,
    LLMOutputError,
    LLMProviderError,
    ModelConfig,
    build_prompt_messages,
    correction_message,
)
from agentops.native_hypotheses import (
    _NON_DEGRADED_STATUS_VALUES,
    INSTRUCTIONS,
    HypothesisProjection,
    NativeHypothesisUpdate,
)
from agentops.ollama import OllamaClient
from agentops.persistence import AgentRunRow, Database, HypothesisDecisionRow, RunJournalRow
from agentops.simulator import PersistentSimulator, ScenarioName, Simulator
from agentops.tools import Actor, Role, ToolError, ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime

HISTORY = "get_deployment_history"
PLAN = ["get_service_status", "get_service_config", "search_logs", "query_metrics"]
FULL_PLAN = ["get_service_status", HISTORY, "search_logs", "query_metrics"]
APPROVER = Actor(actor_id="approver", role=Role.APPROVER)
CANARY = "private-model-words-7731"


class RejectedModel(FakeLLMClient):
    """The fake provider, with chosen hypothesis answers (counted from 1) rejected."""

    def __init__(self, plan, rejected, *, code="LLMOutputInvalid", attempts=1, on_call=None):
        super().__init__(
            configured_responses={
                ("diagnostic_plan", "DiagnosticPlan"): [
                    {"steps": list(plan), "reasoning_summary": "Fixed plan"}
                ]
            }
        )
        self.rejected, self.code, self.attempts = set(rejected), code, attempts
        self.on_call = on_call or {}  # answer number: what to do when it is requested
        self.hypothesis_messages = []

    def generate_structured(self, *, task, messages, **kwargs):
        result = super().generate_structured(task=task, messages=messages, **kwargs)
        if task == "hypothesis_update":
            self.hypothesis_messages.append(list(messages))
            self.on_call.get(len(self.hypothesis_messages), lambda: None)()
            if len(self.hypothesis_messages) in self.rejected:
                raise LLMProviderError(
                    self.code, CANARY, attempts=self.attempts, rule="non_degraded_cause"
                )
            if result.output.hypotheses:
                result.output.hypotheses[0].category = "bad_deployment"
            result.output.diagnosis.category = "bad_deployment"
        return result


def fail(code):
    def raise_failure():
        raise LLMProviderError(code, CANARY, attempts=1)

    return raise_failure


def run(plan, rejected, *, code="LLMOutputInvalid", attempts=1, on_call=None, **limits):
    simulator = Simulator()
    llm = RejectedModel(plan, rejected, code=code, attempts=attempts, on_call=on_call)
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, **limits)
    try:
        result = runtime.run_scenario("bad-deployment")
        if result.run.status is AgentRunStatus.WAITING_FOR_APPROVAL:
            assert simulator.mutation_history() == ()  # a second answer authorizes nothing
            result = runtime.resume_approval(actor=APPROVER, approved=True)
    finally:
        runtime.close()
    return result, llm, simulator


def corrections(messages):
    return [item.content for item in messages if "was rejected" in item.content]


def test_last_answer_is_asked_again_with_the_broken_rule_and_the_run_continues():
    result, llm, simulator = run(FULL_PLAN, {4})

    assert result.state["final_outcome"] == "resolved"
    assert len(simulator.mutation_history()) == 1
    assert len(llm.hypothesis_messages) == 5
    first, second = llm.hypothesis_messages[3:]
    assert corrections(first) == []
    assert second[: len(first)] == first  # the same evidence, plus one fixed correction
    assert second[len(first) :] == [correction_message("non_degraded_cause")]
    assert ANSWER_RULES["non_degraded_cause"] in second[-1].content
    assert CANARY not in json.dumps([item.model_dump() for item in second])
    # The second answer is a model call, not a workflow step.
    without = run(FULL_PLAN, set())[0].state
    assert result.state["step_count"] == without["step_count"]
    assert result.state["llm_call_count"] == without["llm_call_count"] + 1


def test_second_rejection_escalates_without_a_third_call_or_an_action():
    result, llm, simulator = run(FULL_PLAN, {4, 5, 6})
    assert len(llm.hypothesis_messages) == 5
    assert result.state["final_outcome"] == "escalated"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert CANARY not in json.dumps(result.state, default=str)
    assert "proposed_action" not in result.state
    assert simulator.mutation_history() == ()


def test_earlier_answers_are_not_repeated_because_the_next_read_replaces_them():
    _, llm, _ = run(FULL_PLAN, {1, 2, 3})
    assert len(llm.hypothesis_messages) == 4
    assert all(corrections(item) == [] for item in llm.hypothesis_messages)


def test_both_last_answers_around_the_extra_history_read_stay_within_the_limits():
    # Answer 4 ends the plan, answer 6 follows the extra read; both are rejected once.
    result, llm, _ = run(PLAN, {4, 6})
    assert len(llm.hypothesis_messages) == 7
    assert result.state["final_outcome"] == "resolved"
    assert result.state["step_count"] == 28
    assert result.state["llm_call_count"] == 15 <= result.state["max_llm_calls"]


def test_no_second_try_when_the_calls_would_not_cover_the_action_and_its_review():
    # 10 calls up to the rejected answer, then the second answer, proposal and review.
    assert run(FULL_PLAN, {4}, max_llm_calls=13)[0].state["final_outcome"] == "resolved"
    result, llm, _ = run(FULL_PLAN, {4}, max_llm_calls=12)
    assert len(llm.hypothesis_messages) == 4
    assert result.state["last_error_code"] == "LLMOutputInvalid"


@pytest.mark.parametrize(
    ("code", "attempts"),
    [("LLMOutputInvalid", 0), ("LLMIncomplete", 1), ("LLMUnavailable", 1), ("LLMRefusal", 1)],
)
def test_other_failures_are_not_treated_as_a_correctable_answer(code, attempts):
    result, llm, simulator = run(FULL_PLAN, {4}, code=code, attempts=attempts)
    assert all(corrections(item) == [] for item in llm.hypothesis_messages)
    assert result.state.get("final_outcome") != "resolved"
    assert simulator.mutation_history() == ()


def assert_escalated_with_everything_found(result, simulator):
    """The same ending as a run whose last answer was rejected without a second try."""
    assert result.run.status is AgentRunStatus.BLOCKED
    assert result.state["final_outcome"] == "escalated"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert [item["tool_name"] for item in result.state["observations"]] == FULL_PLAN
    assert result.state["hypotheses"] and result.state["diagnosis"]
    assert result.state["step_count"] > 0
    assert "proposed_action" not in result.state
    assert simulator.mutation_history() == ()


@pytest.mark.parametrize(
    "code", ["LLMIncomplete", "LLMTimeout", "LLMRefusal", "LLMOutputTooLarge", "LLMUnavailable"]
)
def test_failed_second_call_keeps_the_investigation(code):
    result, llm, simulator = run(FULL_PLAN, {4}, on_call={5: fail(code)})
    assert len(llm.hypothesis_messages) == 5
    assert_escalated_with_everything_found(result, simulator)


def test_no_second_call_after_the_time_budget_is_spent():
    now = [0.0]
    result, llm, simulator = run(
        FULL_PLAN,
        {4},
        on_call={4: lambda: now.__setitem__(0, 1000.0)},
        clock=lambda: now[0],
        max_active_seconds=90,
    )
    assert len(llm.hypothesis_messages) == 4
    assert_escalated_with_everything_found(result, simulator)


def test_time_budget_spent_between_transport_retries_keeps_the_investigation():
    now = [0.0]

    def time_out_late():
        now[0] = 1000.0
        fail("LLMTimeout")()

    result, llm, simulator = run(
        FULL_PLAN,
        {4},
        on_call={5: time_out_late},
        clock=lambda: now[0],
        max_active_seconds=90,
        max_llm_calls=30,
        model_config=ModelConfig(max_retries=1),
        retry_sleep=lambda seconds: None,
    )
    assert len(llm.hypothesis_messages) == 5
    assert_escalated_with_everything_found(result, simulator)


def test_transport_retries_are_counted_in_the_reserve_for_the_final_review():
    # 10 calls are used; three more answers may each need three physical calls.
    config = ModelConfig(max_retries=2)
    _, llm, _ = run(FULL_PLAN, {4}, max_llm_calls=18, model_config=config)
    assert len(llm.hypothesis_messages) == 4
    _, llm, _ = run(FULL_PLAN, {4}, max_llm_calls=19, model_config=config)
    assert len(llm.hypothesis_messages) == 5


def test_run_already_ended_by_a_failed_read_gets_no_second_try(monkeypatch):
    original = ToolGateway.call

    def call(self, name, *args, **kwargs):
        if name == "query_metrics":
            raise ToolError("fictional read failure")
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(ToolGateway, "call", call)
    result, llm, simulator = run(FULL_PLAN, {4, 5})
    assert len(llm.hypothesis_messages) == 4
    assert result.state["last_error_code"] != "LLMOutputInvalid"  # the first reason stays
    assert simulator.mutation_history() == ()


def durable(tmp_path, llm):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)

    def runtime():
        return IncidentTriageRuntime(
            simulator,
            ToolGateway(simulator, database=database),
            llm,
            database=database,
            checkpoint_path=tmp_path / "checkpoints.sqlite",
        )

    return database, simulator, runtime


def test_crash_during_the_second_call_resumes_and_stays_bounded(tmp_path):
    def crash():
        raise KeyboardInterrupt

    llm = RejectedModel(FULL_PLAN, {4, 6}, on_call={5: crash})
    database, simulator, runtime = durable(tmp_path, llm)
    first = runtime()
    with pytest.raises(KeyboardInterrupt):
        first.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    run = first._run
    first.close()

    second = runtime()
    try:
        waiting = second.run_existing(
            run_id=run.id, environment_id=run.environment_id, scenario=ScenarioName.BAD_DEPLOYMENT
        )
        assert waiting.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        # The lost node starts again: a plain question, then one correction.
        assert [len(corrections(item)) for item in llm.hypothesis_messages[3:]] == [0, 1, 0, 1]
        assert simulator.mutation_history() == ()
        result = second.resume_approval(run_id=run.id, actor=APPROVER, approved=True)
        assert result.state["final_outcome"] == "resolved"
        assert result.state["llm_call_count"] <= result.state["max_llm_calls"]
        assert len(simulator.mutation_history()) == 1
    finally:
        second.close()
        database.engine.dispose()


def test_cancellation_after_the_first_answer_prevents_the_second_call(tmp_path):
    holder = {}

    def cancel():
        with database.session() as session:
            session.query(AgentRunRow).filter_by(id=str(holder["runtime"]._run.id)).update(
                {"cancel_requested_at": utc_now()}
            )

    llm = RejectedModel(FULL_PLAN, {4}, on_call={4: cancel})
    database, simulator, runtime = durable(tmp_path, llm)
    holder["runtime"] = runtime()
    try:
        result = holder["runtime"].run_scenario(ScenarioName.BAD_DEPLOYMENT)
        assert result.run.status is AgentRunStatus.CANCELLED
        assert len(llm.hypothesis_messages) == 4
        assert simulator.mutation_history() == ()
    finally:
        holder["runtime"].close()
        database.engine.dispose()


def test_second_answer_is_recorded_and_charged_once_in_a_durable_run(tmp_path):
    llm = RejectedModel(FULL_PLAN, {4})
    database, simulator, runtime = durable(tmp_path, llm)

    first = runtime()
    try:
        waiting = first.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        assert waiting.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        # The rule survives the journal boundary, which removes the provider's own text.
        assert ANSWER_RULES["non_degraded_cause"] in llm.hypothesis_messages[-1][-1].content
        with database.session() as session:
            calls = (
                session.query(RunJournalRow)
                .filter_by(kind="llm", name="hypothesis_update")
                .filter(RunJournalRow.phase != "started")
                .all()
            )
            assert sorted(row.phase for row in calls) == ["completed"] * 4 + ["failed"]
            assert session.query(HypothesisDecisionRow).count() == 4
    finally:
        first.close()

    second = runtime()
    try:
        result = second.resume_approval(run_id=waiting.run.id, actor=APPROVER, approved=True)
        assert result.state["final_outcome"] == "resolved"
        assert len(simulator.mutation_history()) == 1
    finally:
        second.close()
        database.engine.dispose()
    assert all(CANARY.encode() not in item.read_bytes() for item in tmp_path.glob("*.sqlite*"))


def test_unknown_rule_text_never_reaches_the_prompt():
    assert LLMOutputError("detail", rule=CANARY).rule is None
    assert CANARY not in correction_message(CANARY).content
    assert "match the schema" in correction_message(None).content


# Facts: f1 metric, f2 degraded status, f3 stable deployment, f4 opaque fingerprint.
FACTS = [
    ("p95 latency (ms)", 821.0),
    ("Service health", "degraded"),
    ("Deployment status", "stable"),
    ("Inventory API target fingerprint", "sha256:" + "0" * 64),
]


@pytest.mark.parametrize(
    ("rule", "hypothesis", "answer"),
    [
        ("evidence_without_diagnosis", {}, {"diagnosis_index": None}),
        ("diagnosis_without_evidence", {}, {"diagnosis_evidence_refs": []}),
        ("diagnosis_evidence_unavailable", {}, {"diagnosis_evidence_refs": ["search_logs"]}),
        (
            "diagnosis_evidence_unavailable",
            {},
            {"diagnosis_evidence_refs": ["query_metrics", "query_metrics"]},
        ),
        ("diagnosis_index_unavailable", {}, {"diagnosis_index": 3}),
        ("diagnosis_category_ambiguous", {}, {"repeat": 2}),
        ("same_fact", {"effect_fact": "f1"}, {}),
        ("non_degraded_effect", {"effect_fact": "f3"}, {}),
        ("non_degraded_cause", {"cause_fact": "f3"}, {}),
        ("opaque_fingerprint_cause", {"cause_fact": "f4"}, {}),
        ("status_polarity", {"status": "contradicted"}, {}),
        ("status_polarity", {"status": "retracted"}, {}),
    ],
)
def test_each_broken_rule_is_named_correctly(rule, hypothesis, answer):
    observation = str(uuid4())
    projection = HypothesisProjection(
        {
            "observations": [
                {"observation_id": observation, "tool_name": "query_metrics", "payload": {}}
            ],
            "fact_catalog": [
                {"id": str(uuid4()), "observation_id": observation, "label": label, "value": value}
                for label, value in FACTS
            ],
        }
    )
    item = {
        "existing": None,
        "category": "bad_deployment",
        "confidence": 0.7,
        "status": "supported",
        "cause_fact": "f1",
        "effect_fact": "f2",
        "relation": "may_explain",
        "evidence_polarity": "supporting",
    }
    valid = {
        "hypotheses": [item],
        "needs_more_evidence": False,
        "recommended_next_focus": "",
        "diagnosis_index": 0,
        "diagnosis_evidence_refs": ["query_metrics"],
    }
    projection.project(NativeHypothesisUpdate.model_validate(valid))  # only the change is wrong
    changes = dict(answer)
    hypotheses = [item | hypothesis] * changes.pop("repeat", 1)
    with pytest.raises(LLMOutputError) as caught:
        projection.project(
            NativeHypothesisUpdate.model_validate(valid | {"hypotheses": hypotheses} | changes)
        )
    assert caught.value.rule == rule


def test_status_corrections_name_every_value_that_the_check_rejects():
    for values in _NON_DEGRADED_STATUS_VALUES.values():
        for value in values:
            word = "running" if value is True else value
            assert word in ANSWER_RULES["non_degraded_cause"]
            assert word in ANSWER_RULES["non_degraded_effect"]


class Transport:
    def __init__(self, content):
        self.content, self.requests = content, []

    def request(self, path, payload, *, deadline):
        if path == "/api/tags":
            return {"models": [{"name": "fictional:1b", "digest": "b" * 64}]}
        self.requests.append(payload)
        return {
            "model": "fictional:1b",
            "done": True,
            "done_reason": "stop",
            "message": {"role": "assistant", "content": self.content},
        }


def test_local_model_receives_the_correction_beside_its_own_instructions():
    invalid = {
        "hypotheses": [],
        "needs_more_evidence": False,
        "recommended_next_focus": "",
        "diagnosis_index": None,
        "diagnosis_evidence_refs": ["get_service_status"],
    }
    transport = Transport(json.dumps(invalid))
    client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        model="fictional:1b",
        model_digest="b" * 64,
        transport=transport,
    )
    context = {
        "observations": [
            {"observation_id": "o1", "tool_name": "get_service_status", "payload": {}}
        ]
    }
    messages = build_prompt_messages("hypothesis_update", context)

    def ask(items):
        with pytest.raises(LLMOutputError) as caught:
            client.generate_structured(
                task="hypothesis_update",
                messages=items,
                response_model=HypothesisUpdate,
                config=ModelConfig(model="fictional:1b", timeout_seconds=30),
            )
        return caught.value

    error = ask(messages)
    assert (error.rule, error.attempts) == ("evidence_without_diagnosis", 1)
    ask([*messages, correction_message(error.rule)])

    before, after = transport.requests
    assert before["format"] == after["format"]
    assert [item["role"] for item in after["messages"]] == ["system", "user"]
    assert before["messages"][1] == after["messages"][1]
    system = after["messages"][0]["content"]
    assert system.startswith(INSTRUCTIONS) and "matching this schema" in system
    assert ANSWER_RULES["evidence_without_diagnosis"] in system
    assert "was rejected" not in before["messages"][0]["content"]
