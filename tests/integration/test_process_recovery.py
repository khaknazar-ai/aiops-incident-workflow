from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest

from agentops.persistence import (
    AgentRunRepository,
    ApprovalDecisionRepository,
    ApprovalRepository,
    CheckpointRepository,
    Database,
    ExecutionRow,
    RunLeaseFencedError,
    RunLeaseHeldError,
    RunLeaseRepository,
    SimulationReceiptRow,
)
from agentops.simulator import PersistentSimulator, ScenarioName

WORKER = Path(__file__).with_name("recovery_worker.py")


def test_subprocess_loss_after_receipt_recovers_claim_without_repeating_effect(tmp_path):
    database_url, environment_id, checkpoint_path = _create_environment(tmp_path)
    # Control lease time across real child processes: disk/scheduling latency must
    # not accidentally expire ownership before the intended receipt crash point.
    lease_now = datetime.now(UTC)
    run_id = _run_id_from(
        _run_worker(
            tmp_path,
            database_url=database_url,
            environment_id=environment_id,
            checkpoint_path=checkpoint_path,
            phase="run",
            lease_now=lease_now,
        )
    )
    crashed = _run_worker(
        tmp_path,
        database_url=database_url,
        environment_id=environment_id,
        checkpoint_path=checkpoint_path,
        phase="receipt-crash",
        run_id=run_id,
        lease_now=lease_now,
    )
    assert crashed.returncode == 72, crashed.stderr
    database = Database(database_url)
    try:
        with database.session() as session:
            assert session.query(ExecutionRow).one().status == "CLAIMED"
            assert session.query(SimulationReceiptRow).count() == 1
            leases = RunLeaseRepository(session)
            crashed_lease = leases.require(run_id)
            old_owner, old_generation = crashed_lease.owner_id, crashed_lease.generation
            assert crashed_lease.renewed_at == lease_now.replace(tzinfo=None)
            assert crashed_lease.expires_at == (lease_now + timedelta(seconds=0.2)).replace(
                tzinfo=None
            )
            with pytest.raises(RunLeaseHeldError):
                leases.acquire(
                    run_id,
                    owner_id="premature-recovery",
                    now=lease_now + timedelta(seconds=0.1),
                    ttl_seconds=0.2,
                )
        simulator = PersistentSimulator(database, environment_id)
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
        resumed = _run_worker(
            tmp_path,
            database_url=database_url,
            environment_id=environment_id,
            checkpoint_path=checkpoint_path,
            phase="resume",
            run_id=run_id,
            lease_now=lease_now + timedelta(seconds=0.25),
        )
        assert resumed.returncode == 0, resumed.stderr
        assert json.loads(resumed.stdout.strip().splitlines()[-1])["status"] == "SUCCEEDED"
        with database.session() as session:
            assert session.query(ExecutionRow).one().status == "SUCCEEDED"
            assert session.query(SimulationReceiptRow).count() == 1
            leases = RunLeaseRepository(session)
            recovered_lease = leases.require(run_id)
            assert recovered_lease.generation == old_generation + 1
            assert recovered_lease.owner_id != old_owner
            with pytest.raises(RunLeaseFencedError):
                leases.renew(
                    run_id,
                    owner_id=old_owner,
                    generation=old_generation,
                    now=lease_now + timedelta(seconds=0.25),
                    ttl_seconds=0.2,
                )
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        database.engine.dispose()


def _run_worker(
    tmp_path: Path,
    *,
    database_url: str,
    environment_id: UUID,
    checkpoint_path: Path,
    phase: str,
    run_id: UUID | None = None,
    lease_ttl_seconds: float = 0.2,
    lease_now: datetime | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    source_path = str(Path(__file__).parents[2] / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (source_path, env.get("PYTHONPATH")) if item
    )
    command = [
        sys.executable,
        str(WORKER),
        "--database-url",
        database_url,
        "--environment-id",
        str(environment_id),
        "--checkpoint-path",
        str(checkpoint_path),
        "--phase",
        phase,
        "--lease-ttl-seconds",
        str(lease_ttl_seconds),
    ]
    if run_id is not None:
        command.extend(("--run-id", str(run_id)))
    if lease_now is not None:
        command.extend(("--lease-now", lease_now.isoformat()))
    return subprocess.run(
        command,
        cwd=Path(__file__).parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _run_id_from(process: subprocess.CompletedProcess[str]) -> UUID:
    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout.strip().splitlines()[-1])
    return UUID(payload["run_id"])


def _create_environment(tmp_path: Path) -> tuple[str, UUID, Path]:
    database_path = tmp_path / "domain.sqlite"
    database_url = f"sqlite+pysqlite:///{database_path.as_posix()}"
    database = Database(database_url)
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    environment_id = simulator.environment_identity.environment_id
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    database.engine.dispose()
    return database_url, environment_id, checkpoint_path


def test_subprocess_crash_after_approval_commit_recovers_once(tmp_path: Path) -> None:
    database_url, environment_id, checkpoint_path = _create_environment(tmp_path)

    pending = _run_worker(
        tmp_path,
        database_url=database_url,
        environment_id=environment_id,
        checkpoint_path=checkpoint_path,
        phase="run",
    )
    run_id = _run_id_from(pending)
    crashed = _run_worker(
        tmp_path,
        database_url=database_url,
        environment_id=environment_id,
        checkpoint_path=checkpoint_path,
        phase="approve-crash",
        run_id=run_id,
    )
    assert crashed.returncode == 70, crashed.stderr
    time.sleep(0.25)

    database = Database(database_url)
    try:
        with database.session() as session:
            approval = ApprovalRepository(session).get_for_run(run_id)
            assert approval is not None
            assert approval.status.value == "APPROVED"
            decision = ApprovalDecisionRepository(session).get_for_approval(approval.id)
            assert decision is not None
            checkpoint = CheckpointRepository(session).get_for_run(run_id)
            assert checkpoint is not None
            assert checkpoint.decision_id == decision.id
            run = AgentRunRepository(session).require(run_id)
            assert run.status.value == "WAITING_FOR_APPROVAL"
        simulator = PersistentSimulator(database, environment_id)
        assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"
    finally:
        database.engine.dispose()

    resumed = _run_worker(
        tmp_path,
        database_url=database_url,
        environment_id=environment_id,
        checkpoint_path=checkpoint_path,
        phase="resume",
        run_id=run_id,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout.strip().splitlines()[-1])["status"] == "SUCCEEDED"

    database = Database(database_url)
    try:
        simulator = PersistentSimulator(database, environment_id)
        assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        database.engine.dispose()


def test_subprocess_crash_after_terminal_checkpoint_finalizes_without_replay(
    tmp_path: Path,
) -> None:
    database_url, environment_id, checkpoint_path = _create_environment(tmp_path)

    pending = _run_worker(
        tmp_path,
        database_url=database_url,
        environment_id=environment_id,
        checkpoint_path=checkpoint_path,
        phase="run",
    )
    run_id = _run_id_from(pending)
    crashed = _run_worker(
        tmp_path,
        database_url=database_url,
        environment_id=environment_id,
        checkpoint_path=checkpoint_path,
        phase="finalize-crash",
        run_id=run_id,
    )
    assert crashed.returncode == 71, crashed.stderr
    time.sleep(0.25)

    database = Database(database_url)
    try:
        with database.session() as session:
            run = AgentRunRepository(session).require(run_id)
            assert run.status.value == "RUNNING"
            checkpoint = CheckpointRepository(session).get_for_run(run_id)
            assert checkpoint is not None
            assert checkpoint.checkpoint_kind == "workflow_resumed"
        simulator = PersistentSimulator(database, environment_id)
        assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        database.engine.dispose()

    resumed = _run_worker(
        tmp_path,
        database_url=database_url,
        environment_id=environment_id,
        checkpoint_path=checkpoint_path,
        phase="resume",
        run_id=run_id,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout.strip().splitlines()[-1])["status"] == "SUCCEEDED"

    database = Database(database_url)
    try:
        simulator = PersistentSimulator(database, environment_id)
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        database.engine.dispose()
