"""Subprocess worker used to prove durable approval/checkpoint recovery."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import UUID

from agentops.persistence import Database, OutboxRow
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolGateway
from agentops.worker import CommandWorker, DurableRuntimeFactory, RuntimeCommandExecutor
from agentops.worker.dispatch import DispatchMessage
from agentops.workflows.incident_triage.graph import IncidentTriageRuntime


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument(
        "--phase",
        choices=(
            "run",
            "start",
            "publish-crash",
            "interrupt-crash",
            "approve-crash",
            "finalize-crash",
            "receipt-crash",
            "read-budget-crash",
            "action-budget-crash",
            "verification-budget-crash",
            "ack-crash",
            "resume",
        ),
        required=True,
    )
    parser.add_argument("--run-id")
    parser.add_argument("--lease-ttl-seconds", type=float, default=30.0)
    parser.add_argument("--lease-now", type=datetime.fromisoformat)
    return parser.parse_args()


def _crash_after(point: str):
    exit_code = {"after_approval_commit": 70, "after_graph_checkpoint": 71}[point]

    def inject(actual_point: str) -> None:
        if actual_point == point:
            os._exit(exit_code)

    return inject


def main() -> None:
    args = _parse_args()
    database = Database(args.database_url)
    if args.phase == "ack-crash":
        with database.session() as session:
            row = (
                session.query(OutboxRow)
                .filter_by(aggregate_id=args.run_id, event_type="run.created")
                .one()
            )
            message = DispatchMessage(
                UUID(row.id),
                row.event_key,
                row.event_type,
                row.aggregate_type,
                row.aggregate_id,
                row.payload_json,
                1,
            )
        executor = RuntimeCommandExecutor(
            DurableRuntimeFactory(database, checkpoint_path=Path(args.checkpoint_path))
        )

        def lose_before_ack(message):
            executor(message)
            os._exit(75)

        CommandWorker(lose_before_ack, database=database).handle(message)
        raise RuntimeError("ack crash point was not reached")
    simulator = PersistentSimulator(database, UUID(args.environment_id))
    fault_injector = None
    if args.phase == "approve-crash":
        fault_injector = _crash_after("after_approval_commit")
    elif args.phase == "finalize-crash":
        fault_injector = _crash_after("after_graph_checkpoint")

    def receipt_crash(point: str) -> None:
        if point == "after_backend_receipt":
            os._exit(72)

    gateway = ToolGateway(
        simulator,
        database=database,
        fault_injector=receipt_crash if args.phase == "receipt-crash" else None,
    )
    crash_tool = {
        "read-budget-crash": ("get_service_status", 76),
        "action-budget-crash": ("rollback_deployment", 77),
        "verification-budget-crash": ("verify_service", 78),
    }.get(args.phase)
    if crash_tool is not None:
        call = gateway.call

        def lose_after_tool(tool_name, *call_args, **call_kwargs):
            result = call(tool_name, *call_args, **call_kwargs)
            if tool_name == crash_tool[0]:
                os._exit(crash_tool[1])
            return result

        gateway.call = lose_after_tool
    runtime = IncidentTriageRuntime(
        simulator,
        gateway,
        database=database,
        checkpoint_path=Path(args.checkpoint_path),
        fault_injector=fault_injector,
        lease_ttl_seconds=args.lease_ttl_seconds,
        lease_clock=(lambda: args.lease_now) if args.lease_now is not None else None,
    )
    try:
        if args.phase == "run":
            result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
            print(
                json.dumps(
                    {"run_id": str(result.run.id), "thread_id": result.run.thread_id},
                    sort_keys=True,
                ),
                flush=True,
            )
            return
        if not args.run_id:
            raise ValueError("--run-id is required for a recovery phase")
        if args.phase in {"start", "publish-crash", "interrupt-crash", "read-budget-crash"}:
            if args.phase == "publish-crash":
                policy = runtime._policy_gate

                def crash_after_publication(state):
                    policy(state)
                    os._exit(73)

                runtime._policy_gate = crash_after_publication
            elif args.phase == "interrupt-crash":

                def crash_before_interrupt(state):
                    os._exit(74)

                runtime._human_approval_interrupt = crash_before_interrupt
            result = runtime.run_existing(
                run_id=UUID(args.run_id), environment_id=UUID(args.environment_id)
            )
        else:
            result = runtime.resume_approval(
                actor=Actor(actor_id="approver-1", role=Role.APPROVER),
                approved=True,
                run_id=UUID(args.run_id),
            )
        print(
            json.dumps(
                {
                    "run_id": str(result.run.id),
                    "status": result.run.status.value,
                    "error_code": result.run.last_error_code,
                    "error_message": result.run.last_error_message,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    finally:
        runtime.close()
        database.engine.dispose()


if __name__ == "__main__":
    main()
