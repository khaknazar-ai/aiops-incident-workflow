"""Individual lineage over existing SQLite runtime/journal; no real provider."""

import json
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from test_model_configuration_recovery import _runtime, _seed

from agentops.api.main import create_app
from agentops.domain import AgentRun, AgentRunStatus, Incident, Severity
from agentops.journal import RunJournalRepository
from agentops.journal_contract import observed_facts
from agentops.llm import (
    FakeLLMClient,
    Hypothesis,
    HypothesisClaim,
    HypothesisUpdate,
    LLMTimeoutError,
    ModelConfig,
)
from agentops.persistence import (
    AgentRunRepository,
    Database,
    HypothesisDecisionRow,
    HypothesisLineageError,
    HypothesisLineageRepository,
    HypothesisVersionRow,
    IncidentRepository,
    ObservationRepository,
    RunJournalRow,
    SimulationReceiptRow,
)
from agentops.tools import Actor, Role

CANARY = "fictional-hypothesis-private-CANARY-do-not-store"


def _evidence(database, run):
    with database.session() as session:
        repo = ObservationRepository(session)
        for index, payload in enumerate(
            (
                {"health": "degraded", "version": "v1.8.4"},
                {"metrics": {"p95_latency_ms": 2700.0, "error_rate": 0.084}},
                {"health": "healthy", "version": "v1.8.3"},
            )
        ):
            repo.save(
                run_id=run.id,
                sequence=index,
                environment_id=run.environment_id,
                environment_version=1,
                source_tool="query_metrics" if index == 1 else "get_service_status",
                payload=payload,
            )
        evidence = HypothesisLineageRepository(session).observations(run.id)
    return evidence, observed_facts(evidence)


def _decision(database, run, step):
    with database.session() as session:
        repo = RunJournalRepository(session)
        start = repo.start(run_id=run.id, kind="llm", name="hypothesis_update", logical_step=step)
        return UUID(repo.finish(start, phase="completed", duration_ms=0).id)


def _proposal(facts, previous=None, status="proposed", against=()):
    cause = next(item for item in facts if item.label == "Deployment version")
    effect = next(item for item in facts if item.label == "p95 latency (ms)")
    hypothesis = Hypothesis(
        summary=CANARY,
        confidence=0.6,
        status=status,
        id=previous.id if previous else None,
        version=previous.version if previous else None,
        previous_decision_id=previous.decision_id if previous else None,
        supporting_observation_ids=[cause.observation_id, effect.observation_id],
        contradicting_observation_ids=list(against),
        claim=HypothesisClaim(cause_fact_id=cause.id, effect_fact_id=effect.id),
    )
    return HypothesisUpdate(
        hypotheses=[hypothesis], needs_more_evidence=True, recommended_next_focus=CANARY
    )


def _apply(database, run, step, update):
    decision = _decision(database, run, step)
    with database.session() as session:
        value = HypothesisLineageRepository(session).apply(
            run_id=run.id, logical_step=step, decision_id=decision, updates=update
        )
    return decision, value


def test_individual_identity_versions_and_claim_survive_runtime_reopen(tmp_path):
    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator)
    try:
        pending = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL, (
            pending.run.last_error_code
        )
        with database.session() as session:
            repo = HypothesisLineageRepository(session)
            heads = repo.heads(run.id)
            versions = repo.versions(run.id)
            assert len(heads) == 1
            assert len(versions) >= 2
            assert len({item.id for item in versions}) == 1
            assert all(item.summary == item.claim.summary() for item in versions)
            assert any("Deployment version: v1.8.4" in item.summary for item in versions)
            assert any("error rate" in item.summary for item in versions)
    finally:
        runtime.close()
    reopened = _runtime(tmp_path, database, simulator)
    try:
        result = reopened.resume_approval(
            actor=Actor(actor_id="fixture", role=Role.APPROVER), approved=True, run_id=run.id
        )
        assert result.run.status is AgentRunStatus.SUCCEEDED
        assert len(simulator.mutation_history()) == 1
        with database.session() as session:
            assert HypothesisLineageRepository(session).heads(run.id)[0].id == heads[0].id
    finally:
        reopened.close()
        database.engine.dispose()


def test_four_explicit_statuses_keep_individual_versions_polarity_and_safe_meaning(tmp_path):
    database, _, run = _seed(tmp_path)
    evidence, facts = _evidence(database, run)
    try:
        previous = None
        for step, status in enumerate(("proposed", "supported", "contradicted", "retracted"), 1):
            update = _proposal(
                facts, previous, status, [UUID(evidence[2]["observation_id"])] if step >= 3 else []
            )
            _apply(database, run, step, update)
            with database.session() as session:
                previous = HypothesisLineageRepository(session).heads(run.id)[0]
        url = database.engine.url.render_as_string(hide_password=False)
        database.engine.dispose()
        reopened = Database(url)
        with reopened.session() as session:
            versions = HypothesisLineageRepository(session).versions(run.id)
            assert [item.status for item in versions] == [
                "proposed",
                "supported",
                "contradicted",
                "retracted",
            ]
            assert len({item.id for item in versions}) == 1
            assert versions[-1].previous_version_id == versions[-2].version_id
            assert all(
                "Deployment version: v1.8.4 may explain p95 latency (ms): 2700.0" in item.summary
                for item in versions
            )
            assert versions[0].created_at == versions[-1].created_at
            assert (
                versions[-1].supporting_observation_ids
                != versions[-1].contradicting_observation_ids
            )
            assert CANARY not in json.dumps(
                [row.snapshot_json for row in session.query(HypothesisVersionRow).all()]
            )
        reopened.engine.dispose()
    finally:
        database.engine.dispose()


@pytest.mark.parametrize(
    "reference", ["observation", "hypothesis", "decision", "prior_decision", "fact"]
)
@pytest.mark.parametrize("existing_foreign", [False, True])
def test_unknown_or_foreign_references_fail_without_lineage_or_effect(
    tmp_path, reference, existing_foreign
):
    database, _, run = _seed(tmp_path)
    _, facts = _evidence(database, run)
    _, _ = _apply(database, run, 1, _proposal(facts))
    with database.session() as session:
        first = HypothesisLineageRepository(session).heads(run.id)[0]
        incident = Incident(
            title="Other fixture",
            description="fixture",
            service_name="other",
            severity=Severity.SEV2,
            created_by="fixture",
        )
        other = AgentRun(incident_id=incident.id, environment_id=run.environment_id)
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(other)
    other_evidence, other_facts = _evidence(database, other)
    other_decision, _ = _apply(database, other, 1, _proposal(other_facts))
    with database.session() as session:
        foreign = HypothesisLineageRepository(session).heads(other.id)[0]
    update = _proposal(facts, first, "supported")
    bad = uuid4()
    decision = _decision(database, run, 2)
    hypothesis = update.hypotheses[0]
    if reference == "observation":
        hypothesis.supporting_observation_ids = [
            UUID(other_evidence[0]["observation_id"]) if existing_foreign else bad
        ]
    elif reference == "hypothesis":
        hypothesis.id = foreign.id if existing_foreign else bad
    elif reference == "decision":
        decision = other_decision if existing_foreign else bad
    elif reference == "prior_decision":
        hypothesis.previous_decision_id = other_decision if existing_foreign else bad
    else:
        hypothesis.claim = HypothesisClaim(
            cause_fact_id=other_facts[0].id if existing_foreign else bad, effect_fact_id=facts[1].id
        )
    try:
        with database.session() as session:
            before = session.query(HypothesisVersionRow).count()
            with pytest.raises(HypothesisLineageError):
                HypothesisLineageRepository(session).apply(
                    run_id=run.id, logical_step=2, decision_id=decision, updates=update
                )
            assert session.query(HypothesisVersionRow).count() == before
            assert session.query(SimulationReceiptRow).count() == 0
    finally:
        database.engine.dispose()


def test_duplicate_decision_freezes_snapshot_and_conflicting_replay_is_rejected(tmp_path):
    database, _, run = _seed(tmp_path)
    _, facts = _evidence(database, run)
    update = _proposal(facts)
    decision, original = _apply(database, run, 1, update)
    try:
        with database.session() as session:
            repo = HypothesisLineageRepository(session)
            update.hypotheses[0].summary = "Different discarded provider narrative"
            replay = repo.apply(run_id=run.id, logical_step=1, decision_id=decision, updates=update)
            assert replay == original
            assert session.query(HypothesisVersionRow).count() == 1
            assert session.query(HypothesisDecisionRow).count() == 1
        update.hypotheses[0].confidence = 0.9
        with database.session() as session:
            with pytest.raises(HypothesisLineageError, match="conflicts"):
                HypothesisLineageRepository(session).apply(
                    run_id=run.id, logical_step=1, decision_id=decision, updates=update
                )
    finally:
        database.engine.dispose()


def test_commit_before_checkpoint_recovery_reuses_ids_and_one_effect(tmp_path):
    database, simulator, run = _seed(tmp_path)

    class RuntimeLoss(BaseException):
        pass

    def loss(point):
        if point == "after_hypothesis_commit":
            raise RuntimeLoss()

    runtime = _runtime(tmp_path, database, simulator, fault_injector=loss)
    try:
        with pytest.raises(RuntimeLoss):
            runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
    finally:
        runtime.close()
    with database.session() as session:
        first = HypothesisLineageRepository(session).heads(run.id)[0]
        step = session.query(HypothesisDecisionRow).one().logical_step
    resumed = _runtime(tmp_path, database, simulator)
    try:
        pending = resumed.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        result = resumed.resume_approval(
            actor=Actor(actor_id="fixture", role=Role.APPROVER), approved=True, run_id=run.id
        )
        assert result.run.status is AgentRunStatus.SUCCEEDED
        with database.session() as session:
            assert (
                session.query(HypothesisDecisionRow)
                .filter_by(run_id=str(run.id), logical_step=step)
                .count()
                == 1
            )
            assert (
                session.query(HypothesisVersionRow).filter_by(id=str(first.version_id)).count() == 1
            )
            assert session.query(SimulationReceiptRow).count() == 1
            assert HypothesisLineageRepository(session).heads(run.id)[0].id == first.id
        assert len(simulator.mutation_history()) == 1
    finally:
        resumed.close()
        database.engine.dispose()


def test_invalid_model_update_and_raw_canaries_never_reach_checkpoints_or_projection(
    tmp_path, caplog
):
    class InvalidFake(FakeLLMClient):
        def generate_structured(self, **kwargs):
            result = super().generate_structured(**kwargs)
            if kwargs["response_model"] is HypothesisUpdate:
                result.output.hypotheses[0].summary = CANARY
                result.output.hypotheses[0].supporting_observation_ids = [uuid4()]
                result.output.recommended_next_focus = CANARY
            return result

    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator, client=InvalidFake())
    try:
        result = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert result.run.status is AgentRunStatus.BLOCKED
        with database.session() as session:
            assert session.query(HypothesisVersionRow).count() == 0
            assert (
                session.query(RunJournalRow)
                .filter_by(kind="llm", name="hypothesis_update", phase="failed")
                .count()
                == 5  # One after each of the four planned reads, plus one second try.
            )
            assert session.query(SimulationReceiptRow).count() == 0
        assert CANARY not in caplog.text
    finally:
        runtime.close()
        database.engine.dispose()
    assert all(CANARY.encode() not in item.read_bytes() for item in tmp_path.glob("*.sqlite*"))


def test_retried_assessment_keeps_failed_attempt_and_only_commits_success(tmp_path):
    class RetryFake(FakeLLMClient):
        failed = False

        def generate_structured(self, **kwargs):
            if kwargs["response_model"] is HypothesisUpdate and not self.failed:
                self.failed = True
                raise LLMTimeoutError(CANARY)
            return super().generate_structured(**kwargs)

    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(
        tmp_path,
        database,
        simulator,
        client=RetryFake(),
        config=ModelConfig(max_retries=1),
        retry_sleep=lambda _: None,
    )
    try:
        pending = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        with database.session() as session:
            failed = (
                session.query(RunJournalRow)
                .filter_by(kind="llm", name="hypothesis_update", phase="failed")
                .one()
            )
            assert session.get(HypothesisDecisionRow, failed.id) is None
            assert all(
                session.get(RunJournalRow, row.decision_id).phase == "completed"
                for row in session.query(HypothesisVersionRow).all()
            )
    finally:
        runtime.close()
        database.engine.dispose()


def test_successful_provider_narratives_are_replaced_by_specific_claims_before_all_storage(
    tmp_path, caplog
):
    class PrivateNarrativeFake(FakeLLMClient):
        def generate_structured(self, **kwargs):
            result = super().generate_structured(**kwargs)
            if kwargs["response_model"] is HypothesisUpdate:
                for item in result.output.hypotheses:
                    item.summary = CANARY
                result.output.recommended_next_focus = CANARY
                if result.output.diagnosis:
                    result.output.diagnosis.summary = CANARY
            return result

    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator, client=PrivateNarrativeFake())
    try:
        pending = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        with database.session() as session:
            head = HypothesisLineageRepository(session).heads(run.id)[0]
        with TestClient(
            create_app(
                database,
                api_keys={
                    "public-lineage-reader": {"actor_id": "fixture-reader", "role": "viewer"},
                    "public-no-read": {"actor_id": "limited", "role": "custom", "scopes": []},
                },
                session_secret="public-lineage-fixture-session-secret",
            )
        ) as client:
            headers = {"X-API-Key": "public-lineage-reader"}
            collection = f"/api/v1/runs/{run.id}/hypotheses"
            response = client.get(collection + "?history=true&limit=1", headers=headers)
            assert response.status_code == 200 and len(response.json()) == 1
            assert CANARY not in response.text
            history = client.get(collection + "?history=true&limit=50", headers=headers)
            assert CANARY not in history.text
            assert "Deployment version: v1.8.4" in history.json()[-1]["summary"]
            detail = f"/dashboard/runs/{run.id}/hypotheses/{head.id}"
            page = client.get(detail, headers=headers)
            assert page.status_code == 200 and "uncalibrated" in page.text
            assert "Supporting:" in page.text and "Contradicting:" in page.text
            evidence = f"/dashboard/runs/{run.id}/evidence/{head.supporting_observation_ids[0]}"
            assert client.get(evidence, headers=headers).status_code == 200
            decision = f"/dashboard/runs/{run.id}/journal/{head.decision_id}"
            target = client.get(decision, headers=headers, follow_redirects=False)
            assert target.status_code == 303
            timeline = client.get(target.headers["location"], headers=headers)
            assert timeline.status_code == 200 and f'id="event-{head.decision_id}"' in timeline.text
            full = client.get(f"/dashboard/runs/{run.id}", headers=headers)
            assert "Hypothesis changes" in full.text and "History · v" in full.text
            for output in (page, timeline, full):
                assert CANARY not in output.text
            denied = {"X-API-Key": "public-no-read"}
            for path in (collection, detail, evidence, decision):
                assert client.get(path, headers=denied).status_code == 403
            assert (
                client.get(
                    f"/dashboard/runs/{uuid4()}/hypotheses/{head.id}", headers=headers
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/dashboard/runs/{uuid4()}/evidence/{head.supporting_observation_ids[0]}",
                    headers=headers,
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/dashboard/runs/{uuid4()}/journal/{head.decision_id}", headers=headers
                ).status_code
                == 404
            )
        assert CANARY not in caplog.text
    finally:
        runtime.close()
        database.engine.dispose()
    assert all(CANARY.encode() not in item.read_bytes() for item in tmp_path.glob("*.sqlite*"))


def test_two_hypotheses_in_same_category_keep_distinct_specific_meaning(tmp_path):
    database, _, run = _seed(tmp_path)
    _, facts = _evidence(database, run)
    update = _proposal(facts)
    other = update.hypotheses[0].model_copy(deep=True)
    other.claim = HypothesisClaim(
        cause_fact_id=next(item.id for item in facts if item.label == "Service health"),
        effect_fact_id=next(item.id for item in facts if item.label == "Error rate"),
        relation="associated_with",
    )
    update.hypotheses.append(other)
    try:
        _, value = _apply(database, run, 1, update)
        assert len({item["id"] for item in value["hypotheses"]}) == 2
        assert len({item["summary"] for item in value["hypotheses"]}) == 2
        assert (
            "p95 latency (ms): 2700.0" in value["hypotheses"][0]["summary"]
            or "p95 latency (ms): 2700.0" in value["hypotheses"][1]["summary"]
        )
        assert any(
            "Service health: degraded associated with error rate: 0.084" in item["summary"]
            for item in value["hypotheses"]
        )
    finally:
        database.engine.dispose()


def test_unsupported_unstructured_claim_is_rejected_without_generic_substitution(tmp_path):
    database, _, run = _seed(tmp_path)
    _, facts = _evidence(database, run)
    update = _proposal(facts)
    update.hypotheses[0].claim = None
    try:
        with pytest.raises(HypothesisLineageError, match="structured claim"):
            _apply(database, run, 1, update)
        with database.session() as session:
            assert session.query(HypothesisVersionRow).count() == 0
    finally:
        database.engine.dispose()


def test_owned_model_decision_cannot_be_reassigned_to_another_step(tmp_path):
    database, _, run = _seed(tmp_path)
    _, facts = _evidence(database, run)
    decision = _decision(database, run, 1)
    try:
        with database.session() as session:
            with pytest.raises(HypothesisLineageError, match="another logical step"):
                HypothesisLineageRepository(session).apply(
                    run_id=run.id, logical_step=2, decision_id=decision, updates=_proposal(facts)
                )
    finally:
        database.engine.dispose()


def test_lineage_write_is_fenced_after_takeover_during_model_call(tmp_path):
    from datetime import timedelta

    from agentops.domain import utc_now
    from agentops.persistence import RunLeaseFencedError, RunLeaseRepository

    database, simulator, run = _seed(tmp_path)
    now = utc_now()

    class TakeoverFake(FakeLLMClient):
        def generate_structured(self, **kwargs):
            result = super().generate_structured(**kwargs)
            if kwargs["response_model"] is HypothesisUpdate:
                with database.session() as session:
                    RunLeaseRepository(session).acquire(
                        run.id,
                        owner_id="fixture-new-owner",
                        now=now + timedelta(seconds=31),
                        ttl_seconds=30,
                    )
            return result

    runtime = _runtime(
        tmp_path, database, simulator, client=TakeoverFake(), lease_clock=lambda: now
    )
    try:
        with pytest.raises(RunLeaseFencedError):
            runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        with database.session() as session:
            assert session.query(HypothesisVersionRow).count() == 0
            assert session.query(SimulationReceiptRow).count() == 0
    finally:
        runtime.close()
        database.engine.dispose()


def test_raw_validation_failure_does_not_checkpoint_private_model_input(tmp_path):
    class MalformedFake(FakeLLMClient):
        def generate_structured(self, **kwargs):
            result = super().generate_structured(**kwargs)
            if kwargs["response_model"] is HypothesisUpdate:
                raw = result.output.model_dump(mode="json")
                raw["hypotheses"][0]["id"] = CANARY
                HypothesisUpdate.model_validate(raw)
            return result

    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator, client=MalformedFake())
    try:
        result = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert result.run.status is AgentRunStatus.BLOCKED
        assert result.run.last_error_code == "LLMOutputInvalid"
    finally:
        runtime.close()
        database.engine.dispose()
    assert all(CANARY.encode() not in item.read_bytes() for item in tmp_path.glob("*.sqlite*"))


def test_fresh_0022_preserves_0021_data_without_inventing_hypotheses(tmp_path, monkeypatch):
    from alembic.command import check, upgrade
    from alembic.config import Config
    from sqlalchemy import text

    monkeypatch.delenv("AGENTOPS_DATABASE_URL", raising=False)
    monkeypatch.delenv("AGENTOPS_DATABASE_PASSWORD", raising=False)
    url = f"sqlite+pysqlite:///{(tmp_path / 'migration.sqlite').as_posix()}"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    upgrade(config, "0021_run_journal")
    database = Database(url)
    incident_id, run_id = str(uuid4()), str(uuid4())
    # ORM metadata already describes newer columns, so insert with old SQL.
    with database.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO incidents (id,title,description,service_name,severity,status,"
                "detected_at,created_by,version) VALUES (:id,'Retained','fixture',"
                "'payment-service','SEV2','OPEN','2026-10-23','fixture',1)"
            ),
            {"id": incident_id},
        )
        connection.execute(
            text(
                "INSERT INTO agent_runs (id,incident_id,status,workflow_name,workflow_version,"
                "state_schema_version,policy_version,tool_registry_version,thread_id,"
                "step_count,llm_call_count,tool_call_count) VALUES (:id,:incident,"
                "'QUEUED','incident_triage','0.1.0',1,'0.1.0','0.1.0','old-thread',0,0,0)"
            ),
            {"id": run_id, "incident": incident_id},
        )
    with database.session() as session:
        start = RunJournalRepository(session).start(
            run_id=run_id, kind="node", name="triage", logical_step=1
        )
        event_id = start.id
    upgrade(config, "head")
    check(config)
    try:
        with database.session() as session:
            assert session.get(RunJournalRow, event_id).run_id == run_id
            assert session.query(HypothesisVersionRow).count() == 0
            assert session.query(HypothesisDecisionRow).count() == 0
    finally:
        database.engine.dispose()


def test_in_memory_offline_graph_keeps_structured_hypotheses_without_database():
    from agentops.simulator import ScenarioName, Simulator
    from agentops.tools import ToolGateway
    from agentops.workflows.incident_triage import IncidentTriageRuntime

    simulator = Simulator()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator))
    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
    assert pending.state["hypothesis_ids"]
    assert all("claim" in item and "id" in item for item in pending.state["hypotheses"])


@pytest.mark.parametrize(
    "scenario,category,cause_label",
    [
        ("connection-pool-exhaustion", "connection_pool_exhaustion", "Pool waiters"),
        ("external-dependency-outage", "external_dependency_outage", "Upstream 5xx"),
        ("queue-backlog", "queue_consumer_failure", "Worker running"),
        ("invalid-configuration", "invalid_configuration", "Inventory API target fingerprint"),
    ],
)
def test_other_visible_causes_keep_their_specific_claim(tmp_path, scenario, category, cause_label):
    from agentops.simulator import PersistentSimulator, ScenarioName

    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'semantic.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName(scenario))
    runtime = _runtime(tmp_path, database, simulator)
    try:
        result = runtime.run_scenario(scenario)
        assert result.run.last_error_code != "LLMOutputInvalid"
        with database.session() as session:
            repo = HypothesisLineageRepository(session)
            head = repo.heads(result.run.id)[0]
            assert head.category == category
            assert head.claim.cause.label == cause_label
            assert head.claim.relation == "may_explain"
            assert head.supporting_observation_ids
            assert head.summary == head.claim.summary()
            if scenario == "invalid-configuration":
                assert head.claim.effect.label == "DNS errors"
                stored = json.dumps(
                    [row.snapshot_json for row in session.query(HypothesisVersionRow)]
                )
                assert "stale-inventory.internal" not in stored
                assert "sha256:" in head.summary
        assert simulator.mutation_history() == ()
    finally:
        runtime.close()
        database.engine.dispose()


def test_diagnosis_cannot_borrow_an_unrelated_hypothesis_summary(tmp_path):
    from agentops.llm import DiagnosisAssessment

    database, simulator, run = _seed(tmp_path)
    _, facts = _evidence(database, run)
    update = _proposal(facts)
    update.diagnosis = DiagnosisAssessment(
        category="external_dependency_outage", summary=CANARY, evidence_refs=[]
    )
    try:
        with pytest.raises(HypothesisLineageError, match="matching observed hypothesis"):
            _apply(database, run, 1, update)
        with database.session() as session:
            assert session.query(HypothesisVersionRow).count() == 0
            assert session.query(HypothesisDecisionRow).count() == 0
        assert simulator.mutation_history() == ()
    finally:
        database.engine.dispose()
