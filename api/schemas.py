"""Pydantic response models for the AgentScope scoring API.

Phase 5 scope only: a typed mirror of detectors.aggregator.aggregate_run()'s
documented return shape, used solely for response validation/serialization
and OpenAPI docs. No field is renamed or reshaped relative to that
contract -- this module adds typing on top of it, not a new shape.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class SchemaGateResult(BaseModel):
    """Mirrors aggregate_run()'s `schema_gate` field exactly."""

    passed: bool
    reason: str


class SignalResult(BaseModel):
    """Mirrors one entry of aggregate_run()'s `signals` field exactly."""

    available: bool
    triggered: bool | None
    penalty: int
    reason: str


class ScoreResponse(BaseModel):
    """Mirrors aggregate_run()'s full return shape exactly.

    See detectors/aggregator.py:aggregate_run for the authoritative
    description of every field.
    """

    run_id: uuid.UUID | None
    passed: bool
    score: int
    reason: str
    schema_gate: SchemaGateResult
    signals: dict[str, SignalResult]
    warnings: list[str]


class EvaluateRequest(BaseModel):
    """Request body for POST /evaluate."""

    query: str = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        """Reject whitespace-only queries; min_length=1 alone would still accept them."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace-only")
        return stripped


class EvaluateResponse(BaseModel):
    """Response body for POST /evaluate.

    `evaluation` is exactly what /score/{run_id} returns for this same
    run_id -- reused, not reshaped.
    """

    query: str
    answer: str
    run_id: uuid.UUID
    evaluation: ScoreResponse


class RunSummary(BaseModel):
    """Public response shape for one row from GET /runs.

    A subset of the `runs` table (see models.py's Run model) -- only
    the fields the frontend's run-history page needs. No `end_time`
    field: the Run model/`runs` table has no such column (only
    `start_time` is tracked -- see CLAUDE.md's documented schema), so
    it's omitted here rather than fabricated as an always-null field.
    """

    run_id: uuid.UUID
    status: str | None
    start_time: datetime | None
    total_tokens: int | None
    total_latency_ms: int | None


class StepDetail(BaseModel):
    """Public response shape for one row from GET /runs/{run_id}'s `steps` list.

    A subset of the `steps` table (see models.py's Step model) -- only
    the fields useful for inspecting one run's execution trace. No
    `run_id`/`parent_step_id` fields: redundant with the parent
    RunDetail this is always nested under.
    """

    step_id: uuid.UUID
    step_index: int | None
    node_name: str | None
    tool_name: str | None
    tool_args: dict | None
    output: str | None
    tokens: int | None
    latency_ms: int | None


class RunDetail(BaseModel):
    """Public response shape for GET /runs/{run_id}.

    Run-level fields plus its steps, ordered by step_index ascending
    (NULL step_index sorts last -- see api/routes/runs.py). No
    evaluation/score fields -- that stays the responsibility of
    /score/{run_id} and /evaluate.
    """

    run_id: uuid.UUID
    status: str | None
    start_time: datetime | None
    total_tokens: int | None
    total_latency_ms: int | None
    steps: list[StepDetail]


class IngestResponse(BaseModel):
    """Response body for POST /ingest.

    Mirrors ingest.py:main()'s printed summary (trace count, step count)
    as a typed HTTP response -- no new counting logic, just the same
    numbers ingest.py already computes, wrapped for JSON.
    """

    status: str
    runs_ingested: int
    steps_ingested: int
    message: str
