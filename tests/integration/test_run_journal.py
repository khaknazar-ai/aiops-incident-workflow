"""Fictional SQLite-only journal, recovery, projection and pre-persistence safety."""

import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_model_configuration_recovery import _runtime, _seed

from agentops.api.main import create_app
from agentops.domain import AgentRunStatus
from agentops.journal import JournalConflict, RunJournalRepository
from agentops.llm import FakeLLMClient, LLMTimeoutError, ModelConfig
from agentops.persistence import (
    AgentRunRepository,
    AuditEventRow,
    Database,
    ObservationRow,
    PersistenceError,
    RunJournalRow,
    SimulationReceiptRow,
)
from agentops.simulator import PersistentSimulator
from agentops.tools import Actor, Role, ToolExecutionError

# Fictional marker, not an actual credential. No .env/provider is accessed.
CANARY = "fictional-journal-private-marker-DO-NOT-STORE"
APPROVER = Actor(actor_id="fixture-reviewer", role=Role.APPROVER)


def _client(database):
    return TestClient(
        create_app(
            database,
            api_keys={
                "public-journal-viewer": {"actor_id": "fixture-reader", "role": "viewer"},
                "public-no-read": {"actor_id": "fixture-limited", "role": "custom", "scopes": []},
            },
            session_secret="public-journal-test-session-secret",
        )
    )


def _history(database, run_id):
    with database.session() as session:
        return (
            session.query(RunJournalRow)
            .filter_by(run_id=str(run_id))
            .order_by(RunJournalRow.sequence)
            .all()
        )


def test_new_history_survives_reopen_and_links_approval_observations_and_one_effect(tmp_path):
    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator)
    try:
        pending = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
    finally:
        runtime.close()
    assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
    before = _history(database, run.id)
    assert any(r.name == "human_approval_interrupt" and r.phase == "interrupted" for r in before)
    url = database.engine.url.render_as_string(hide_password=False)
    database.engine.dispose()
    reopened = Database(url)
    simulator = PersistentSimulator(reopened, run.environment_id)
    runtime = _runtime(tmp_path, reopened, simulator)
    try:
        result = runtime.resume_approval(actor=APPROVER, approved=True, run_id=run.id)
        assert result.run.status is AgentRunStatus.SUCCEEDED
        rows = _history(reopened, run.id)
        assert [r.sequence for r in rows] == list(range(1, len(rows) + 1))
        assert len({r.id for r in rows}) == len(rows)
        assert all(r.model_configuration_id == pending.run.model_configuration_id for r in rows)
        assert any(r.facts_json.get("verification_passed") is True for r in rows)
        assert any(r.facts_json.get("run_status") == "SUCCEEDED" for r in rows)
        assert any(r.links_json.get("approval_id") for r in rows)
        assert any(r.links_json.get("receipt_ids") for r in rows)
        with reopened.session() as session:
            observations = session.query(ObservationRow).filter_by(run_id=str(run.id)).all()
            starts = {r.attempt_id for r in rows if r.kind == "tool" and r.phase == "started"}
            assert observations and all(o.tool_call_id in starts for o in observations)
            assert session.query(SimulationReceiptRow).count() == 1
        # Command delivery replay returns durable result and appends no attempt.
        count = len(rows)
        replayed = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert replayed.state["replayed"] is True
        assert len(_history(reopened, run.id)) == count
        with _client(reopened) as client:
            headers = {"X-API-Key": "public-journal-viewer"}
            api = client.get(f"/api/v1/runs/{run.id}/timeline?limit=500", headers=headers)
            assert api.status_code == 200
            assert any(
                r["payload"].get("facts", {}).get("verification_passed") is True for r in api.json()
            )
            page = client.get(f"/dashboard/runs/{run.id}", headers=headers)
            assert page.status_code == 200
            assert "Verification passed." in page.text
            assert "Technical details" in page.text
            assert "Paused for human review." in page.text
    finally:
        runtime.close()
        reopened.engine.dispose()


def test_failed_tool_canary_is_absent_from_persisted_history_api_html_and_logs(tmp_path, caplog):
    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator)

    def failure(*args, **kwargs):
        raise ToolExecutionError(CANARY)

    runtime.gateway.call = failure
    try:
        result = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert result.run.status is AgentRunStatus.BLOCKED
        rows = _history(database, run.id)
        assert any(r.kind == "tool" and r.phase == "failed" for r in rows)
        assert all(CANARY not in json.dumps(r.facts_json) for r in rows)
        with _client(database) as client:
            headers = {"X-API-Key": "public-journal-viewer"}
            assert (
                CANARY
                not in client.get(f"/api/v1/runs/{run.id}/timeline?limit=500", headers=headers).text
            )
            assert CANARY not in client.get(f"/dashboard/runs/{run.id}", headers=headers).text
        assert CANARY not in caplog.text
    finally:
        runtime.close()
        database.engine.dispose()
    assert all(CANARY.encode() not in p.read_bytes() for p in tmp_path.glob("*.sqlite*"))


def test_failed_then_retried_model_attempts_have_distinct_ids_and_safe_codes(tmp_path, caplog):
    class RetryFake(FakeLLMClient):
        failed = False

        def generate_structured(self, **kwargs):
            if not self.failed:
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
        runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        rows = [r for r in _history(database, run.id) if r.kind == "llm" and r.name == "triage"]
        assert [r.phase for r in rows] == ["started", "failed", "started", "completed"]
        assert [r.attempt_number for r in rows] == [1, 1, 2, 2]
        assert len({r.attempt_id for r in rows}) == 2
        assert len({r.step_id for r in rows}) == 1
        assert rows[1].facts_json["error_code"] == "LLMTimeout"
        assert CANARY not in caplog.text
    finally:
        runtime.close()
        database.engine.dispose()
    assert all(CANARY.encode() not in p.read_bytes() for p in tmp_path.glob("*.sqlite*"))


def test_concurrent_duplicate_events_have_one_sequence_and_atomic_projection(tmp_path):
    database, _, run = _seed(tmp_path)
    attempt = uuid4()

    def start(_):
        with database.session() as session:
            return (
                RunJournalRepository(session)
                .start(
                    run_id=run.id,
                    kind="node",
                    name="triage",
                    logical_step=1,
                    attempt_id=attempt,
                    facts={"summary": CANARY, "api_key": CANARY},
                )
                .id
            )

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(start, range(4)))
        assert len(set(ids)) == 1
        with database.session() as session:
            begin = session.get(RunJournalRow, ids[0])
            repo = RunJournalRepository(session)
            first = repo.finish(
                begin, phase="completed", duration_ms=10, facts={"raw_result": CANARY}
            )
            replay = repo.finish(
                begin, phase="completed", duration_ms=999, facts={"raw_result": CANARY}
            )
            assert first.id == replay.id
        rows = _history(database, run.id)
        assert [r.sequence for r in rows] == [1, 2]
        with database.session() as session:
            assert session.query(AuditEventRow).count() == 2
            assert CANARY not in json.dumps(
                [r.payload_json for r in session.query(AuditEventRow).all()]
            )
        with database.session() as session:
            begin = session.get(RunJournalRow, ids[0])
            with pytest.raises(JournalConflict):
                RunJournalRepository(session).finish(begin, phase="failed", duration_ms=20)
    finally:
        database.engine.dispose()


def test_concurrent_distinct_attempts_keep_order_and_cross_run_parent_is_rejected(tmp_path):
    database, _, run = _seed(tmp_path)

    def append(index):
        with database.session() as session:
            row = RunJournalRepository(session).start(
                run_id=run.id, kind="node", name="triage", logical_step=index
            )
            return row.id

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(append, range(8)))
        rows = _history(database, run.id)
        assert len(set(ids)) == 8
        assert [r.sequence for r in rows] == list(range(1, 9))
        with database.session() as session:
            with pytest.raises(PersistenceError, match="parent"):
                RunJournalRepository(session).start(
                    run_id=run.id,
                    kind="tool",
                    name="get_service_status",
                    logical_step=1,
                    step_id=uuid4(),
                )
    finally:
        database.engine.dispose()


def test_existing_timeline_scope_exact_filters_and_compact_pagination(tmp_path):
    database, _, run = _seed(tmp_path)
    try:
        with database.session() as session:
            repo = RunJournalRepository(session)
            for i in range(31):
                started = repo.start(run_id=run.id, kind="node", name="triage", logical_step=i)
                repo.finish(started, phase="completed", duration_ms=1)
            repo.start(run_id=run.id, kind="node", name="review", logical_step=32)
        with _client(database) as client:
            headers = {"X-API-Key": "public-journal-viewer"}
            path = f"/dashboard/runs/{run.id}"
            page = client.get(path + "?page_size=25", headers=headers)
            assert page.status_code == 200
            assert "32 matching records" in page.text
            assert "Page 1 of 2" in page.text
            assert page.text.count("<h2>Triage</h2>") == 25
            second = client.get(path + "?page_size=25&page=2", headers=headers)
            assert second.text.count("<h2>Triage</h2>") == 6
            assert "Attempt started." in second.text
            exact = client.get(path + "?event_type=journal.node.started", headers=headers)
            assert "32 matching records" in exact.text
            assert "COMPLETED" not in exact.text
            denied = {"X-API-Key": "public-no-read"}
            assert client.get(path, headers=denied).status_code == 403
            assert client.get(f"/api/v1/runs/{run.id}/timeline", headers=denied).status_code == 403
            assert client.get(path).status_code == 401
            assert client.get(f"/dashboard/runs/{uuid4()}", headers=headers).status_code == 404
    finally:
        database.engine.dispose()


def test_interrupted_effect_attempt_recovery_records_replay_without_duplicate_receipt(tmp_path):
    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator)
    pending = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
    call = runtime.gateway.call

    class RuntimeLoss(BaseException):
        pass

    def lose_after_effect(name, *args, **kwargs):
        result = call(name, *args, **kwargs)
        if name == "rollback_deployment":
            raise RuntimeLoss()
        return result

    runtime.gateway.call = lose_after_effect
    try:
        with pytest.raises(RuntimeLoss):
            runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
    finally:
        runtime.close()
    assert len(simulator.mutation_history()) == 1
    resumed = _runtime(tmp_path, database, simulator)
    try:
        result = resumed.resume_approval(actor=APPROVER, approved=True, run_id=run.id)
        assert result.run.status is AgentRunStatus.SUCCEEDED
        rows = _history(database, run.id)
        rollback = [r for r in rows if r.kind == "tool" and r.name == "rollback_deployment"]
        assert [r.phase for r in rollback] == ["started", "interrupted", "started", "completed"]
        assert rollback[0].attempt_id != rollback[2].attempt_id
        assert rollback[2].attempt_number == 2
        with database.session() as session:
            assert session.query(SimulationReceiptRow).count() == 1
        assert len(simulator.mutation_history()) == 1
    finally:
        resumed.close()
        database.engine.dispose()


def test_stale_lease_cannot_append_journal_start(tmp_path):
    from datetime import timedelta

    from agentops.domain import utc_now
    from agentops.persistence import RunLeaseFencedError, RunLeaseRepository

    database, simulator, run = _seed(tmp_path)
    now = utc_now()
    runtime = _runtime(tmp_path, database, simulator, lease_clock=lambda: now)
    runtime._run = run
    try:
        runtime._acquire_reservation()
        runtime._acquire_lease()
        with database.session() as session:
            RunLeaseRepository(session).acquire(
                run.id, owner_id="new-owner", now=now + timedelta(seconds=31), ttl_seconds=30
            )
        with pytest.raises(RunLeaseFencedError):
            with runtime._journal_attempt("node", "triage", {}):
                pytest.fail("stale runtime entered the operation")
        assert _history(database, run.id) == []
    finally:
        runtime.close()
        database.engine.dispose()


def test_new_0021_migration_preserves_old_observations_and_has_no_fabricated_history(
    tmp_path, monkeypatch
):
    from alembic.command import check, upgrade
    from alembic.config import Config
    from sqlalchemy import text

    monkeypatch.delenv("AGENTOPS_DATABASE_URL", raising=False)
    monkeypatch.delenv("AGENTOPS_DATABASE_PASSWORD", raising=False)
    url = f"sqlite+pysqlite:///{(tmp_path / 'migration.sqlite').as_posix()}"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    upgrade(config, "0020_run_model_configuration")
    database = Database(url)
    incident_id, run_id = str(uuid4()), str(uuid4())
    old_observation_id = str(uuid4())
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
        connection.execute(
            text(
                "INSERT INTO run_observations (id,run_id,sequence,environment_id,"
                "environment_version,"
                "source_tool,payload_json,observed_at) VALUES (:id,:run,0,'fixture',1,"
                "'get_service_status','{}','2026-10-23')"
            ),
            {"id": old_observation_id, "run": run_id},
        )
    upgrade(config, "head")
    check(config)
    try:
        with database.session() as session:
            assert session.get(ObservationRow, old_observation_id).tool_call_id is None
            assert session.query(RunJournalRow).count() == 0
            assert AgentRunRepository(session).require(run_id).model_configuration is None
    finally:
        database.engine.dispose()


@pytest.mark.parametrize("error_type", [LLMTimeoutError, TimeoutError, ConnectionError])
def test_terminal_provider_error_is_cleaned_before_checkpoint_persistence(
    tmp_path, caplog, error_type
):
    class BrokenFake(FakeLLMClient):
        def generate_structured(self, **kwargs):
            raise error_type(CANARY)

    database, simulator, run = _seed(tmp_path)
    runtime = _runtime(tmp_path, database, simulator, client=BrokenFake())
    try:
        result = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert result.run.status is AgentRunStatus.BLOCKED
        assert result.run.last_error_code in {"LLMTimeout", "LLMUnavailable"}
        assert CANARY not in caplog.text
    finally:
        runtime.close()
        database.engine.dispose()
    assert all(CANARY.encode() not in p.read_bytes() for p in tmp_path.glob("*.sqlite*"))
