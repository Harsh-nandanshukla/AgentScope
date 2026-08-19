from __future__ import annotations

from fastapi import FastAPI
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from api.rate_limit import limiter
from api.routes.evaluate import router as evaluate_router
from api.routes.ingest import router as ingest_router
from api.routes.runs import router as runs_router
from api.routes.score import router as score_router

app = FastAPI(
    title="AgentScope Scoring API",
    root_path="/agentscope",
)

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)

app.include_router(score_router)
app.include_router(evaluate_router)
app.include_router(runs_router)
app.include_router(ingest_router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check -- confirms the FastAPI service is up. No DB/LLM calls."""
    return {"status": "ok"}