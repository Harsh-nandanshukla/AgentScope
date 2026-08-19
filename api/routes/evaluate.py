"""The /evaluate endpoint for AgentScope.

Phase 5 scope only: the single user-facing endpoint that runs a query
through the existing LangGraph test agent, persists the resulting
LangSmith trace via the existing ingestion pipeline (ingest.py), and
scores it via the existing detector/judge/aggregator orchestration
already implemented for /score/{run_id} (api/routes/score.py) -- called
directly, not duplicated.

No agent, ingestion, detector, or scoring logic is (re)implemented
here; this module's only job is the glue between "run a query" and
"score the resulting run_id":

    query -> agent.graph.app (via main.run_query) -> LangSmith trace
          -> ingest.py (fetch + flatten + persist)
          -> api.routes.score.score_run (detectors + judge + aggregator)
"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, HTTPException
from langchain_core.tracers.langchain import wait_for_all_tracers

import ingest
from agent.config import settings
from api.routes.score import score_run
from api.schemas import EvaluateRequest, EvaluateResponse
from main import run_query

logger = logging.getLogger(__name__)

router = APIRouter()

# LangSmith trace ingestion is asynchronous (runs are uploaded from a
# background thread); wait_for_all_tracers() flushes that queue, but the
# run may not be immediately queryable via the API afterward. A short,
# bounded retry absorbs that lag without masking a genuine failure.
TRACE_FETCH_MAX_ATTEMPTS = 5
TRACE_FETCH_RETRY_SECONDS = 1.0


def _run_agent(query: str) -> tuple[str, uuid.UUID]:
    """Run `query` through the existing LangGraph agent, pinning its trace's run_id.

    Reuses main.run_query() (the same function backing the CLI) rather
    than invoking agent.graph.app directly, so there is exactly one
    place that knows how to build the initial state and extract the
    final answer. Passing config={"run_id": ...} pins the resulting
    LangSmith trace's root run ID to a value we already know, so it can
    be looked up afterward without guessing which trace belongs to this
    call.

    Returns:
        (answer, run_id)
    """
    run_id = uuid.uuid4()
    answer = run_query(query, config={"run_id": run_id})
    return answer, run_id


def _fetch_and_persist_trace(run_id: uuid.UUID) -> None:
    """Wait for the LangSmith trace to become complete, then persist it.

    LangSmith trace upload is asynchronous. The root run can become
    queryable before all descendant runs are visible through the trace
    query. We therefore require the descendant-run set to stabilize across
    two consecutive reads before persisting the trace.
    """
    client = ingest.get_client()

    last_error: Exception | None = None
    previous_child_ids: tuple[str, ...] | None = None
    stable_reads = 0

    for attempt in range(1, TRACE_FETCH_MAX_ATTEMPTS + 1):
        try:
            root_run = client.read_run(str(run_id))

            # Root must be finished before we treat the trace as ready.
            if getattr(root_run, "end_time", None) is None:
                raise RuntimeError(
                    f"Root run {run_id} is visible but not finished yet."
                )

            trace_runs = ingest.fetch_trace_runs(
                client,
                str(root_run.trace_id),
            )

            child_runs = sorted(
                (
                    run
                    for run in trace_runs
                    if run.id != root_run.id
                ),
                key=lambda run: run.start_time,
            )

            current_child_ids = tuple(
                str(run.id)
                for run in child_runs
            )

            if current_child_ids == previous_child_ids:
                stable_reads += 1
            else:
                stable_reads = 0
                previous_child_ids = current_child_ids

            # Require two consecutive identical descendant sets.
            if stable_reads >= 1:
                run_row = ingest.build_run_row(root_run)

                step_rows = [
                    ingest.build_step_row(
                        run,
                        run_row["run_id"],
                        step_index,
                    )
                    for step_index, run in enumerate(child_runs)
                ]

                ingest.persist_traces(
                    [(run_row, step_rows)]
                )

                logger.info(
                    "Persisted complete trace %s with %d child runs.",
                    run_id,
                    len(step_rows),
                )
                return

            logger.info(
                "Trace %s not stable yet: attempt=%d child_runs=%d.",
                run_id,
                attempt,
                len(child_runs),
            )

        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning(
                "Trace fetch attempt %d/%d failed for run_id=%s: %s",
                attempt,
                TRACE_FETCH_MAX_ATTEMPTS,
                run_id,
                exc,
            )

        if attempt < TRACE_FETCH_MAX_ATTEMPTS:
            time.sleep(TRACE_FETCH_RETRY_SECONDS)

    raise RuntimeError(
        f"Trace for run_id={run_id} did not become complete/stable "
        f"within {TRACE_FETCH_MAX_ATTEMPTS} attempts."
    ) from last_error


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate(request: EvaluateRequest) -> dict:
    """Run a query through the agent, persist its trace, and score it.

    request.query is already validated non-empty by EvaluateRequest.
    Every failure in the run/persist path is logged in full server-side
    and surfaced to the caller as a generic 502/503 -- no stack traces
    or internal details (API keys, DB connection strings, etc.) are
    included in the response.
    """
    if not settings.langchain_tracing_v2:
        raise HTTPException(
            status_code=503,
            detail=(
                "LangSmith tracing is disabled (LANGCHAIN_TRACING_V2); "
                "/evaluate requires it to persist and score the run."
            ),
        )

    try:
        answer, run_id = _run_agent(request.query)
        wait_for_all_tracers()
        _fetch_and_persist_trace(run_id)
    except Exception:
        logger.exception("Failed to run and persist the agent trace for query=%r", request.query)
        raise HTTPException(
            status_code=502,
            detail="Failed to run the agent and persist its trace.",
        )

    evaluation = score_run(run_id)

    return {
        "query": request.query,
        "answer": answer,
        "run_id": run_id,
        "evaluation": evaluation,
    }
