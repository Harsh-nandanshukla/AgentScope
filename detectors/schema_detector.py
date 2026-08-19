"""Rule-based schema detector for AgentScope.

Phase 3 scope only: read-only analysis of Run/Step records already
ingested into Postgres (via ingest.py). No LLM usage, no LangSmith
calls, no database writes — this operates purely on data already at rest.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select

from database import get_session
from models import Run, Step


def load_run_and_steps(run_id: uuid.UUID) -> tuple[Run | None, list[Step]]:
    """Load a Run (if it exists) and its Steps, ordered by step_index.

    Steps with a NULL step_index are still included here (unlike the loop
    detector's loader) since a missing step_index is itself a schema issue
    this detector needs to see. They sort after all non-NULL steps.

    Args:
        run_id: The run to load.

    Returns:
        (run, steps) — run is None if no such run exists.
    """
    with get_session() as session:
        run = session.get(Run, run_id)
        stmt = (
            select(Step)
            .where(Step.run_id == run_id)
            .order_by(Step.step_index.is_(None), Step.step_index)
        )
        steps = list(session.scalars(stmt))
    return run, steps


def _validate_run(run: Run | None) -> list[str]:
    """Check that the run exists and has its required fields populated."""
    if run is None:
        return ["Run does not exist."]

    issues = []
    if run.run_id is None:
        issues.append("Run is missing run_id.")
    if not run.status:
        issues.append("Run is missing status.")
    if run.start_time is None:
        issues.append("Run is missing start_time.")
    return issues


def _validate_steps_exist(steps: list[Step]) -> list[str]:
    """Check that the run has at least one step."""
    if not steps:
        return ["Run has no steps."]
    return []


def _validate_step_fields(steps: list[Step]) -> list[str]:
    """Check that each step has its required identifying fields."""
    issues = []
    for step in steps:
        label = str(step.step_id) if step.step_id is not None else "<missing step_id>"
        if step.step_id is None:
            issues.append("A step is missing step_id.")
        if step.run_id is None:
            issues.append(f"Step {label} is missing run_id.")
        if step.step_index is None:
            issues.append(f"Step {label} is missing step_index.")
    return issues


def _validate_step_ordering(steps: list[Step]) -> list[str]:
    """Check that step_index values are non-negative and unique.

    Steps with a NULL step_index are skipped here since they're already
    reported by _validate_step_fields.
    """
    issues = []
    seen_indexes: set[int] = set()
    for step in steps:
        if step.step_index is None:
            continue
        if step.step_index < 0:
            issues.append(f"Step {step.step_id} has a negative step_index.")
        if step.step_index in seen_indexes:
            issues.append(f"Duplicate step_index {step.step_index} found.")
        seen_indexes.add(step.step_index)
    return issues


def _validate_tool_consistency(steps: list[Step]) -> list[str]:
    """Check that steps recording a tool call also record its arguments."""
    issues = []
    for step in steps:
        if step.tool_name and step.tool_args is None:
            issues.append(
                f"Step {step.step_id} names tool '{step.tool_name}' but has no tool_args."
            )
    return issues


def _format_result(issues: list[str], step_count: int) -> dict[str, Any]:
    """Convert a collected list of issues into the detector's structured result."""
    if not issues:
        return {
            "schema_valid": True,
            "reason": "No schema issues found.",
            "issues": [],
            "step_count": step_count,
        }

    return {
        "schema_valid": False,
        "reason": f"Found {len(issues)} schema issue(s).",
        "issues": issues,
        "step_count": step_count,
    }


def check_schema(run_id: uuid.UUID) -> dict[str, Any]:
    """Validate a run and its steps against AgentScope's expected schema.

    Loads the run and its steps, then runs a fixed sequence of small
    checks (run fields, step existence, step fields, step ordering, and
    tool_name/tool_args consistency), collecting every issue found.

    Args:
        run_id: The run to validate.

    Returns:
        A structured, deterministic result:
        {
            "schema_valid": bool,
            "reason": str,
            "issues": list[str],
            "step_count": int,
        }
    """
    run, steps = load_run_and_steps(run_id)

    issues: list[str] = []
    issues += _validate_run(run)
    issues += _validate_steps_exist(steps)
    issues += _validate_step_fields(steps)
    issues += _validate_step_ordering(steps)
    issues += _validate_tool_consistency(steps)

    return _format_result(issues, len(steps))
