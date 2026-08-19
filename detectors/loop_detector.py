"""Rule-based loop detector for AgentScope.

Phase 3 scope only: read-only analysis of Step records already ingested
into Postgres (via ingest.py). No LLM usage, no LangSmith calls, no
database writes — this operates purely on data already at rest.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from sqlalchemy import select

from database import get_session
from models import Step

DEFAULT_MIN_REPEATS = 2
DEFAULT_MAX_PERIOD = 5


def load_ordered_steps(run_id: uuid.UUID) -> list[Step]:
    """Load every Step belonging to a run, ordered by step_index.

    Args:
        run_id: The run to load steps for.

    Returns:
        Steps in execution order. Steps with a NULL step_index are
        excluded, since execution order can't be determined for them.
    """
    with get_session() as session:
        stmt = (
            select(Step)
            .where(Step.run_id == run_id, Step.step_index.is_not(None))
            .order_by(Step.step_index)
        )
        return list(session.scalars(stmt))


def _args_hash(tool_args: dict[str, Any] | None) -> str | None:
    """Deterministically hash a step's tool_args for equality comparison."""
    if tool_args is None:
        return None
    canonical = json.dumps(tool_args, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _step_signature(step: Step) -> tuple[str, str | None]:
    """Build a comparable signature for one step: (label, args_hash).

    Per CLAUDE.md's loop-detection method (hash of tool_name + tool_args),
    generalized to non-tool steps via node_name so the full ordered trace
    can be scanned as a single signature sequence.
    """
    label = step.tool_name or step.node_name or "unknown"
    return label, _args_hash(step.tool_args)


def _find_repeating_block(
    signatures: list[tuple[str, str | None]],
    min_repeats: int = DEFAULT_MIN_REPEATS,
    max_period: int = DEFAULT_MAX_PERIOD,
) -> dict[str, Any] | None:
    """Find the largest contiguous block of signatures that repeats consecutively.

    Scans period lengths from 1 up to max_period. For each period, walks
    the sequence looking for a block that repeats at least min_repeats
    times back-to-back. Among all candidates found, returns the one
    covering the most steps (period * repeat_count); ties keep the
    earliest, shortest-period match found, so the result is deterministic.
    """
    best: dict[str, Any] | None = None

    for period in range(1, max_period + 1):
        i = 0
        while i + 2 * period <= len(signatures):
            block = signatures[i : i + period]
            if block == signatures[i + period : i + 2 * period]:
                repeat_count = 2
                j = i + 2 * period
                while j + period <= len(signatures) and block == signatures[j : j + period]:
                    repeat_count += 1
                    j += period
                if repeat_count >= min_repeats:
                    covered = period * repeat_count
                    if best is None or covered > best["covered"]:
                        best = {
                            "start_index": i,
                            "period": period,
                            "repeat_count": repeat_count,
                            "covered": covered,
                            "block": block,
                        }
                i = j
            else:
                i += 1

    return best


def _format_result(match: dict[str, Any] | None) -> dict[str, Any]:
    """Convert a raw match (or lack thereof) into the detector's structured result."""
    if match is None:
        return {
            "loop_detected": False,
            "reason": "No repeated execution pattern found.",
            "repeated_nodes": [],
            "loop_length": 0,
            "repeat_count": 0,
        }

    repeated_nodes = [label for label, _ in match["block"]]
    return {
        "loop_detected": True,
        "reason": (
            f"Detected a {match['period']}-step pattern "
            f"({' -> '.join(repeated_nodes)}) repeating "
            f"{match['repeat_count']} times consecutively."
        ),
        "repeated_nodes": repeated_nodes,
        "loop_length": match["period"],
        "repeat_count": match["repeat_count"],
    }


def detect_loop(run_id: uuid.UUID) -> dict[str, Any]:
    """Detect a simple repeated execution pattern within a run's steps.

    Loads the run's ordered steps, builds a signature per step (its
    tool/node name plus a hash of tool_args), and scans for a contiguous
    block of signatures that repeats at least twice back-to-back.

    Args:
        run_id: The run to analyze.

    Returns:
        A structured, deterministic result:
        {
            "loop_detected": bool,
            "reason": str,
            "repeated_nodes": list[str],
            "loop_length": int,
            "repeat_count": int,
        }
    """
    steps = load_ordered_steps(run_id)
    signatures = [_step_signature(step) for step in steps]
    match = _find_repeating_block(signatures)
    return _format_result(match)
