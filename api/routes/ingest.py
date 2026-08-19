"""The /ingest endpoint for AgentScope.

Thin FastAPI wrapper around the existing ingest.py pipeline. Reuses
ingest.py's `ingest_project()` (LangSmith fetch + flatten) and
`persist_traces()` (Postgres persistence) exactly as its CLI entrypoint
(`ingest.py:main`) does -- no trace-fetching, flattening, or
persistence logic is duplicated here. No detector, judge, or aggregator
calls -- this route's only job is to trigger ingestion and report the
result.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from agent.config import settings
from ingest import ingest_project, persist_traces

from api.schemas import IngestResponse

logger = logging.getLogger(__name__)

router = APIRouter()

# Matches ingest.py's CLI default (see ingest.py:main's --limit argument).
INGEST_DEFAULT_LIMIT = 10


@router.post("/ingest", response_model=IngestResponse)
def trigger_ingest(
    project: str = settings.langchain_project, limit: int = INGEST_DEFAULT_LIMIT
) -> IngestResponse:
    """Trigger the existing LangSmith -> flatten -> Postgres ingestion pipeline.

    `project`/`limit` default to the same values ingest.py's CLI uses
    (settings.langchain_project, 10), and are accepted as optional query
    params purely so this endpoint doesn't lose the CLI's existing
    flexibility -- no new ingestion behavior is added.

    On any failure (LangSmith fetch or Postgres persistence), the full
    exception is logged server-side and a generic 500 is returned --
    never the exception text, which could contain connection strings or
    API details.
    """
    try:
        traces = ingest_project(project, limit)
        written = persist_traces(traces)
    except Exception:
        logger.exception("Ingestion failed for project=%s limit=%s", project, limit)
        raise HTTPException(status_code=500, detail="Ingestion failed. See server logs for details.")

    step_count = sum(len(step_rows) for _, step_rows in traces)
    return IngestResponse(
        status="success",
        runs_ingested=written,
        steps_ingested=step_count,
        message=f"Ingested {written} run(s) and {step_count} step(s) from project '{project}'.",
    )
