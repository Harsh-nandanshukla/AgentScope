"""LangSmith trace ingestion for AgentScope.

Phase 2 scope only: pull runs from LangSmith via `langsmith.Client()`,
flatten them into row-shaped dicts matching the Postgres `runs`/`steps`
schema (see CLAUDE.md), and persist them via the existing `database.py`/
`models.py` ORM layer.
"""

from __future__ import annotations

import argparse
import uuid
from typing import Any

from langsmith import Client
from langsmith.schemas import Run
from sqlalchemy import select
from sqlalchemy.orm import Session

from agent.config import settings
from database import get_session
from models import Run as RunModel
from models import Step as StepModel


def get_client() -> Client:
    """Build a LangSmith client from the LANGCHAIN_* environment variables."""
    return Client()


def fetch_root_runs(client: Client, project_name: str, limit: int) -> list[Run]:
    """Fetch the most recent top-level runs (one per `app.invoke()` call).

    Args:
        client: An authenticated LangSmith client.
        project_name: The LangSmith project to pull runs from.
        limit: Maximum number of root runs to fetch.
    """
    return list(client.list_runs(project_name=project_name, is_root=True, limit=limit))


def fetch_trace_runs(client: Client, trace_id: str) -> list[Run]:
    """Fetch every run (root and all descendants) belonging to one trace."""
    return list(client.list_runs(trace_id=trace_id))


def _run_status(run: Run) -> str:
    """Derive a simple success/error status string for a run."""
    status = getattr(run, "status", None)
    return status if status else ("error" if run.error else "success")


def _run_latency_ms(run: Run) -> int | None:
    """Compute a run's wall-clock latency in milliseconds, if it has finished."""
    if run.end_time is None:
        return None
    return int((run.end_time - run.start_time).total_seconds() * 1000)


def build_run_row(root_run: Run) -> dict[str, Any]:
    """Flatten a root run into a dict matching the future `runs` table row.

    Column mapping per CLAUDE.md: run_id, agent_name, status, total_tokens,
    total_latency_ms, start_time.
    """
    return {
        "run_id": str(root_run.id),
        "agent_name": root_run.name,
        "status": _run_status(root_run),
        "total_tokens": getattr(root_run, "total_tokens", None),
        "total_latency_ms": _run_latency_ms(root_run),
        "start_time": root_run.start_time,
    }


def build_step_row(run: Run, root_run_id: str, step_index: int) -> dict[str, Any]:
    """Flatten one descendant run into a dict matching the future `steps` row.

    Column mapping per CLAUDE.md: step_id, run_id, parent_step_id, node_name,
    tool_name, tool_args, output, tokens, latency_ms, step_index.
    """
    is_tool_run = run.run_type == "tool"
    return {
        "step_id": str(run.id),
        "run_id": root_run_id,
        "parent_step_id": str(run.parent_run_id) if run.parent_run_id else None,
        "node_name": run.name,
        "tool_name": run.name if is_tool_run else None,
        "tool_args": run.inputs,
        "output": run.outputs,
        "tokens": getattr(run, "total_tokens", None),
        "latency_ms": _run_latency_ms(run),
        "step_index": step_index,
    }


def flatten_trace(client: Client, root_run: Run) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch and flatten one full trace into a (run row, step rows) pair."""
    run_row = build_run_row(root_run)

    trace_runs = fetch_trace_runs(client, str(root_run.trace_id))
    child_runs = sorted(
        (run for run in trace_runs if run.id != root_run.id),
        key=lambda run: run.start_time,
    )
    step_rows = [
        build_step_row(run, run_row["run_id"], step_index)
        for step_index, run in enumerate(child_runs)
    ]
    return run_row, step_rows


def ingest_project(
    project_name: str, limit: int
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Fetch and flatten the most recent traces from a LangSmith project."""
    client = get_client()
    root_runs = fetch_root_runs(client, project_name, limit)
    return [flatten_trace(client, root_run) for root_run in root_runs]


def _to_run_model(run_row: dict[str, Any]) -> RunModel:
    """Convert a flattened run row dict into a `Run` ORM object."""
    return RunModel(
        run_id=uuid.UUID(run_row["run_id"]),
        agent_name=run_row["agent_name"],
        status=run_row["status"],
        total_tokens=run_row["total_tokens"],
        total_latency_ms=run_row["total_latency_ms"],
        start_time=run_row["start_time"],
    )


def _to_step_model(step_row: dict[str, Any]) -> StepModel:
    """Convert a flattened step row dict into a `Step` ORM object."""
    parent_step_id = step_row["parent_step_id"]
    output = step_row["output"]
    return StepModel(
        step_id=uuid.UUID(step_row["step_id"]),
        run_id=uuid.UUID(step_row["run_id"]),
        parent_step_id=uuid.UUID(parent_step_id) if parent_step_id else None,
        node_name=step_row["node_name"],
        tool_name=step_row["tool_name"],
        tool_args=step_row["tool_args"],
        output=str(output) if output is not None else None,
        tokens=step_row["tokens"],
        latency_ms=step_row["latency_ms"],
        step_index=step_row["step_index"],
    )


def persist_trace(
    session: Session, run_row: dict[str, Any], step_rows: list[dict[str, Any]]
) -> None:
    """Add one flattened trace (a Run and its Steps) to a session, unpersisted."""
    session.add(_to_run_model(run_row))
    session.add_all(_to_step_model(step_row) for step_row in step_rows)


def persist_traces(traces: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> int:
    """Persist every not-yet-stored flattened trace to Postgres in a single session.

    Idempotent: a trace whose run_id already exists in `runs` is skipped
    entirely -- neither its Run row nor its Step rows are inserted --
    rather than raising a duplicate-key error when the same LangSmith
    traces are ingested again. This can't orphan steps: Step.run_id is a
    foreign key into `runs`, and persist_trace() always adds a run and
    all of its steps to the same session/commit, so an existing run row
    guarantees its steps were already written too.

    `traces` is filtered down to just the newly-persisted entries in
    place (not merely everything fetched), so a caller that inspects it
    after this call -- e.g. to count newly-persisted steps -- sees only
    what was actually written.

    Returns:
        The number of traces newly persisted.
    """
    with get_session() as session:
        fetched_ids = {uuid.UUID(run_row["run_id"]) for run_row, _ in traces}
        existing_ids = set(
            session.scalars(select(RunModel.run_id).where(RunModel.run_id.in_(fetched_ids)))
        )
        new_traces = [
            (run_row, step_rows)
            for run_row, step_rows in traces
            if uuid.UUID(run_row["run_id"]) not in existing_ids
        ]
        for run_row, step_rows in new_traces:
            persist_trace(session, run_row, step_rows)

    traces[:] = new_traces
    return len(new_traces)


def main() -> None:
    """Minimal CLI entrypoint: fetch, flatten, and persist recent traces."""
    parser = argparse.ArgumentParser(
        description="Pull, flatten, and persist LangSmith traces for AgentScope."
    )
    parser.add_argument(
        "--project", default=settings.langchain_project, help="LangSmith project name."
    )
    parser.add_argument(
        "--limit", type=int, default=10, help="Number of recent traces to fetch."
    )
    args = parser.parse_args()

    traces = ingest_project(args.project, args.limit)

    print(f"Fetched {len(traces)} trace(s) from project '{args.project}'.")
    for run_row, step_rows in traces:
        print(f"  run_id={run_row['run_id']} status={run_row['status']} steps={len(step_rows)}")

    written = persist_traces(traces)
    print(f"Persisted {written} trace(s) to Postgres.")


if __name__ == "__main__":
    main()
 