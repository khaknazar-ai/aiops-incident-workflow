from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event, Lock

from fastapi.testclient import TestClient

import agentops.api.main as api_main
from agentops.api.main import create_app
from agentops.domain import stable_parameter_hash
from agentops.persistence import (
    Database,
    EvaluationJobRepository,
    EvaluationJobRow,
    EvaluationRunRow,
)


def test_cross_instance_claim_precedes_execution_and_bounds_unique_work(tmp_path, monkeypatch):
    url = "sqlite+pysqlite:///" + (tmp_path / "admission.sqlite").as_posix()
    first_database = Database(url)
    second_database = Database(url)
    keys = {"op": {"actor_id": "operator", "role": "operator"}}
    first = TestClient(create_app(first_database, api_keys=keys, auto_create_schema=True))
    second = TestClient(create_app(second_database, api_keys=keys, auto_create_schema=True))
    entered = Event()
    release = Event()
    guard = Lock()
    calls = []
    original = api_main.run_evaluation

    def blocked_run(**kwargs):
        with guard:
            calls.append(kwargs)
        entered.set()
        assert release.wait(timeout=15)
        return original(**kwargs)

    monkeypatch.setattr(api_main, "run_evaluation", blocked_run)
    headers = {"X-API-Key": "op", "Idempotency-Key": "same-key"}
    payload = {"mode": "fake", "seed": 77}
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            original_request = pool.submit(
                first.post, "/api/v1/evaluations", headers=headers, json=payload
            )
            assert entered.wait(timeout=10)
            duplicate = pool.submit(
                second.post, "/api/v1/evaluations", headers=headers, json=payload
            )
            replay = duplicate.result(timeout=5)
            assert replay.status_code == 202
            job_id = replay.json()["id"]
            assert replay.json()["status"] == "RUNNING"
            conflict = second.post(
                "/api/v1/evaluations", headers=headers, json={"mode": "fake", "seed": 78}
            )
            assert conflict.status_code == 409
            unique = second.post(
                "/api/v1/evaluations",
                headers={**headers, "Idempotency-Key": "another-key"},
                json=payload,
            )
            assert unique.status_code == 429
            assert len(calls) == 1
            release.set()
            finished = original_request.result(timeout=15)
        assert finished.status_code == 201
        assert finished.json()["id"] == job_id
        replay = second.post("/api/v1/evaluations", headers=headers, json=payload)
        assert replay.status_code == 201
        assert replay.json() == finished.json()
        assert len(calls) == 1
    finally:
        release.set()
        first_database.engine.dispose()
        second_database.engine.dispose()


def test_failed_executor_is_durable_and_never_blindly_rerun(tmp_path, monkeypatch):
    url = "sqlite+pysqlite:///" + (tmp_path / "failed.sqlite").as_posix()
    database = Database(url)
    keys = {"op": {"actor_id": "operator", "role": "operator"}}
    client = TestClient(create_app(database, api_keys=keys, auto_create_schema=True))
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("secret synthetic detail must not be published")

    monkeypatch.setattr(api_main, "run_evaluation", fail)
    headers = {"X-API-Key": "op", "Idempotency-Key": "failure"}
    payload = {"mode": "fake", "seed": 77}
    first = client.post("/api/v1/evaluations", headers=headers, json=payload)
    assert first.status_code == 503
    assert first.json()["status"] == "FAILED"
    assert "secret synthetic detail" not in first.text
    database.engine.dispose()
    recreated = Database(url)
    second = TestClient(create_app(recreated, api_keys=keys, auto_create_schema=True))
    replay = second.post("/api/v1/evaluations", headers=headers, json=payload)
    assert replay.status_code == 503
    assert replay.json() == first.json()
    assert len(calls) == 1
    with recreated.session() as session:
        assert session.query(EvaluationJobRow).one().active_slot is None
        assert session.query(EvaluationRunRow).count() == 0
    recreated.engine.dispose()


def test_capacity_collision_stays_bounded_when_incumbent_finishes_before_reread(
    tmp_path, monkeypatch
):
    database = Database("sqlite+pysqlite:///" + (tmp_path / "capacity-race.sqlite").as_posix())
    keys = {"op": {"actor_id": "operator", "role": "operator"}}
    client = TestClient(create_app(database, api_keys=keys, auto_create_schema=True))
    payload = {"mode": "fake", "seed": 77}
    with database.session() as session:
        incumbent = EvaluationJobRepository(session).claim(
            actor_id="operator",
            key="incumbent",
            fingerprint=stable_parameter_hash(payload),
            mode="fake",
            seed=77,
        )
    original = EvaluationJobRepository.get_request
    reads = 0

    def interleaved_read(self, actor_id, key):
        nonlocal reads
        if key == "challenger":
            reads += 1
            if reads == 2:
                with database.session() as another:
                    assert EvaluationJobRepository(another).finish(
                        incumbent.id,
                        owner_token=incumbent.owner_token,
                        succeeded=False,
                        error_code="FinishedDuringCapacityRace",
                    )
        return original(self, actor_id, key)

    monkeypatch.setattr(EvaluationJobRepository, "get_request", interleaved_read)
    response = client.post(
        "/api/v1/evaluations",
        headers={"X-API-Key": "op", "Idempotency-Key": "challenger"},
        json=payload,
    )
    assert reads == 2
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "EvaluationCapacityExceeded"
    database.engine.dispose()


def test_expired_unknown_executor_is_quarantined_without_releasing_capacity(tmp_path, monkeypatch):
    database = Database("sqlite+pysqlite:///" + (tmp_path / "quarantine.sqlite").as_posix())
    keys = {"op": {"actor_id": "operator", "role": "operator"}}
    client = TestClient(create_app(database, api_keys=keys, auto_create_schema=True))
    payload = {"mode": "fake", "seed": 77}
    with database.session() as session:
        job = EvaluationJobRepository(session).claim(
            actor_id="operator",
            key="orphan",
            fingerprint=stable_parameter_hash(payload),
            mode="fake",
            seed=77,
        )
        job.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        job_id, owner = job.id, job.owner_token

    def forbidden_execution(**kwargs):
        raise AssertionError("quarantined work must never be rerun")

    monkeypatch.setattr(api_main, "run_evaluation", forbidden_execution)
    headers = {"X-API-Key": "op", "Idempotency-Key": "orphan"}
    replay = client.post("/api/v1/evaluations", headers=headers, json=payload)
    assert replay.status_code == 503
    assert replay.json()["status"] == "QUARANTINED"
    inspected = client.get(f"/api/v1/evaluation-jobs/{job_id}", headers=headers)
    assert inspected.status_code == 200
    assert inspected.json() == replay.json()
    unique = client.post(
        "/api/v1/evaluations", headers={**headers, "Idempotency-Key": "new"}, json=payload
    )
    assert unique.status_code == 429
    with database.session() as session:
        repository = EvaluationJobRepository(session)
        assert repository.get(job_id).active_slot == 1
        assert not repository.finish(job_id, owner_token="stale-owner", succeeded=False)
        # Only the original owner, after observing its executor return, may end
        # the quarantine; the idempotency key remains tied to failure.
        assert repository.finish(
            job_id, owner_token=owner, succeeded=False, error_code="EvaluationInterrupted"
        )
    replay = client.post("/api/v1/evaluations", headers=headers, json=payload)
    assert replay.json()["status"] == "FAILED"
    database.engine.dispose()


def test_process_death_after_admission_survives_application_recreation(tmp_path, monkeypatch):
    url = "sqlite+pysqlite:///" + (tmp_path / "process-death.sqlite").as_posix()
    database = Database(url)
    database.create_schema()
    script = """
import os, sys
from agentops.persistence import Database, EvaluationJobRepository
from agentops.domain import stable_parameter_hash
database = Database(sys.argv[1])
with database.session() as session:
    EvaluationJobRepository(session).claim(
        actor_id='operator', key='process-death', mode='fake', seed=77,
        fingerprint=stable_parameter_hash({'mode': 'fake', 'seed': 77}),
    )
os._exit(29)
"""
    child = subprocess.run(
        [sys.executable, "-c", script, url], env=os.environ.copy(), timeout=10, check=False
    )
    assert child.returncode == 29
    with database.session() as session:
        row = session.query(EvaluationJobRow).one()
        row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        job_id = row.id
    database.engine.dispose()
    restarted = Database(url)
    keys = {"op": {"actor_id": "operator", "role": "operator"}}
    client = TestClient(create_app(restarted, api_keys=keys, auto_create_schema=True))
    calls = []

    def never_run(**kwargs):
        calls.append(kwargs)
        raise AssertionError("orphaned evaluation must not rerun")

    monkeypatch.setattr(api_main, "run_evaluation", never_run)
    replay = client.post(
        "/api/v1/evaluations",
        headers={"X-API-Key": "op", "Idempotency-Key": "process-death"},
        json={"mode": "fake", "seed": 77},
    )
    assert replay.status_code == 503
    assert replay.json()["id"] == job_id
    assert replay.json()["status"] == "QUARANTINED"
    assert calls == []
    with restarted.session() as session:
        assert session.query(EvaluationJobRow).one().active_slot == 1
        assert session.query(EvaluationRunRow).count() == 0
    restarted.engine.dispose()
