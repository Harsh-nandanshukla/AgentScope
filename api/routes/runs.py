"""The /runs endpoint for AgentScope.

Phase 5 scope only: list previously ingested runs from Postgres for the
frontend's run-history page. Purely a read of the `runs` table -- no
writes, no detector/judge calls, no scoring. Evaluation stays the
responsibility of /score/{run_id} and /evaluate.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from database import get_session
from models import Run, Step

from api.schemas import RunDetail, RunSummary, StepDetail

router = APIRouter()

# Reasonable fixed cap so the endpoint never returns an unbounded number
# of rows. Not exposed as a query param yet -- no pagination/filtering
# in this phase (see CLAUDE.md Phase 5 scope).
RUNS_DEFAULT_LIMIT = 20


def _to_run_summary(run: Run) -> RunSummary:
    """Convert one Run ORM row into its public response shape.

    Built explicitly here (rather than relying on Pydantic's
    from_attributes) so the ORM instance itself never crosses the route
    boundary -- only this plain, typed shape does.
    """
    return RunSummary(
        run_id=run.run_id,
        status=run.status,
        start_time=run.start_time,
        total_tokens=run.total_tokens,
        total_latency_ms=run.total_latency_ms,
    )


@router.get("/runs", response_model=list[RunSummary])
def list_runs() -> list[RunSummary]:
    """Return the most recently started runs, newest first.

    A single read-only SELECT ordered by start_time descending, capped
    at RUNS_DEFAULT_LIMIT rows.
    """
    with get_session() as session:
        stmt = select(Run).order_by(Run.start_time.desc()).limit(RUNS_DEFAULT_LIMIT)
        runs = session.scalars(stmt).all()
        return [_to_run_summary(run) for run in runs]


def _to_step_detail(step: Step) -> StepDetail:
    """Convert one Step ORM row into its public response shape.

    Built explicitly here (rather than relying on Pydantic's
    from_attributes) so the ORM instance itself never crosses the route
    boundary -- only this plain, typed shape does.
    """
    return StepDetail(
        step_id=step.step_id,
        step_index=step.step_index,
        node_name=step.node_name,
        tool_name=step.tool_name,
        tool_args=step.tool_args,
        output=step.output,
        tokens=step.tokens,
        latency_ms=step.latency_ms,
    )


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: uuid.UUID) -> RunDetail:
    """Return one run's details plus its steps, ordered by step_index ascending.

    Invalid `run_id` values (not a valid UUID) never reach this
    function -- FastAPI/Pydantic reject them with a 422 response before
    the path operation is called, since `run_id` is typed as
    `uuid.UUID`. A `run_id` that is a valid UUID but has no matching
    row returns 404. NULL step_index values are sorted last via
    `nulls_last()` rather than erroring or sorting arbitrarily.
    """
    with get_session() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"No run found with run_id={run_id}")

        steps_stmt = (
            select(Step)
            .where(Step.run_id == run_id)
            .order_by(Step.step_index.asc().nulls_last())
        )
        steps = session.scalars(steps_stmt).all()

        return RunDetail(
            run_id=run.run_id,
            status=run.status,
            start_time=run.start_time,
            total_tokens=run.total_tokens,
            total_latency_ms=run.total_latency_ms,
            steps=[_to_step_detail(step) for step in steps],
        )
