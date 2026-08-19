"""Rule-based budget detector for AgentScope.

Phase 3 scope only: read-only analysis of Run/Step records already
ingested into Postgres (via ingest.py). No LLM usage, no LangSmith
calls, no database writes — this operates purely on data already at rest.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select

from database import get_session
from models import Run, Step

# Configurable thresholds. Deliberately simple, hardcoded constants for
# the first version rather than external configuration.
DEFAULT_TOKEN_LIMIT = 10_000
DEFAULT_LATENCY_LIMIT_MS = 60_000  # 60 seconds


def load_run(run_id: uuid.UUID) -> Run:
    """Load a single Run record by its primary key.

    Args:
        run_id: The run to load.

    Returns:
        The matching Run.

    Raises:
        ValueError: If no run exists with the given run_id.
    """
    with get_session() as session:
        run = session.get(Run, run_id)
    if run is None:
        raise ValueError(f"No run found with run_id={run_id}")
    return run


def summarize_steps(run_id: uuid.UUID) -> dict[str, int]:
    """Compute step-level totals for a run directly from the steps table.

    Used as a fallback when a run's own total_tokens/total_latency_ms
    columns are NULL (not every ingested run has those aggregates set).

    Args:
        run_id: The run to summarize.

    Returns:
        {"step_count": int, "step_token_total": int, "step_latency_total_ms": int}
    """
    with get_session() as session:
        stmt = select(
            func.count(Step.step_id),
            func.coalesce(func.sum(Step.tokens), 0),
            func.coalesce(func.sum(Step.latency_ms), 0),
        ).where(Step.run_id == run_id)
        step_count, token_total, latency_total = session.execute(stmt).one()

    return {
        "step_count": int(step_count),
        "step_token_total": int(token_total),
        "step_latency_total_ms": int(latency_total),
    }


def _resolve_total(run_value: int | None, step_total: int) -> int:
    """Prefer the run's own aggregate column; fall back to summed steps."""
    return run_value if run_value is not None else step_total


def _build_reason(
    token_exceeded: bool,
    latency_exceeded: bool,
    total_tokens: int,
    total_latency_ms: int,
    token_limit: int,
    latency_limit_ms: int,
) -> str:
    """Build a human-readable explanation for the budget check outcome."""
    if not token_exceeded and not latency_exceeded:
        return "Run is within token and latency budgets."

    violations = []
    if token_exceeded:
        violations.append(f"tokens {total_tokens} > limit {token_limit}")
    if latency_exceeded:
        violations.append(f"latency_ms {total_latency_ms} > limit {latency_limit_ms}")
    return "Budget exceeded: " + "; ".join(violations)


def check_budget(
    run_id: uuid.UUID,
    token_limit: int = DEFAULT_TOKEN_LIMIT,
    latency_limit_ms: int = DEFAULT_LATENCY_LIMIT_MS,
) -> dict[str, Any]:
    """Check whether a run exceeded its token and/or latency budget.

    Uses the run's own total_tokens/total_latency_ms when present, and
    falls back to summed step-level values when they're NULL.

    Args:
        run_id: The run to analyze.
        token_limit: Maximum allowed total tokens for the run.
        latency_limit_ms: Maximum allowed total latency, in milliseconds.

    Returns:
        A structured, deterministic result:
        {
            "budget_exceeded": bool,
            "reason": str,
            "total_tokens": int,
            "total_latency_ms": int,
            "token_limit": int,
            "latency_limit_ms": int,
            "step_count": int,
        }
    """
    run = load_run(run_id)
    step_totals = summarize_steps(run_id)

    total_tokens = _resolve_total(run.total_tokens, step_totals["step_token_total"])
    total_latency_ms = _resolve_total(run.total_latency_ms, step_totals["step_latency_total_ms"])

    token_exceeded = total_tokens > token_limit
    latency_exceeded = total_latency_ms > latency_limit_ms

    return {
        "budget_exceeded": token_exceeded or latency_exceeded,
        "reason": _build_reason(
            token_exceeded, latency_exceeded, total_tokens, total_latency_ms,
            token_limit, latency_limit_ms,
        ),
        "total_tokens": total_tokens,
        "total_latency_ms": total_latency_ms,
        "token_limit": token_limit,
        "latency_limit_ms": latency_limit_ms,
        "step_count": step_totals["step_count"],
    }
