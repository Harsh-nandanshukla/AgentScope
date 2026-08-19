"""FastAPI application entrypoint for the AgentScope scoring API.

Phase 5 scope only: wires up the /score, /evaluate, /runs, and /ingest
routers, plus a bare /health liveness check. Per CLAUDE.md's
architecture, this is the "FastAPI (scoring API)" service, run
separately from the LangGraph test agent's CLI entrypoint (main.py at
the repo root) -- run with `uvicorn api.main:app`.
"""

from __future__ import annotations

from fastapi import FastAPI

from api.routes.evaluate import router as evaluate_router
from api.routes.ingest import router as ingest_router
from api.routes.runs import router as runs_router
from api.routes.score import router as score_router

app = FastAPI(title="AgentScope Scoring API")

app.include_router(score_router)
app.include_router(evaluate_router)
app.include_router(runs_router)
app.include_router(ingest_router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check -- confirms the FastAPI service is up. No DB/LLM calls."""
    return {"status": "ok"}
