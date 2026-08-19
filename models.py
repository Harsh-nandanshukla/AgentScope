"""ORM models for the AgentScope Postgres schema.

Phase 2 scope only: the Run and Step models, matching the runs/steps
schema in CLAUDE.md exactly. No table creation, migrations, or queries
here — see database.py for the Engine/Session setup this module builds on.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import ForeignKey, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class Run(Base):
    """One LangGraph agent invocation — one root LangSmith trace."""

    __tablename__ = "runs"

    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    agent_name: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)
    total_tokens: Mapped[int | None] = mapped_column()
    total_latency_ms: Mapped[int | None] = mapped_column()
    start_time: Mapped[datetime | None] = mapped_column()

    steps: Mapped[list["Step"]] = relationship(back_populates="run")


class Step(Base):
    """One node/tool execution within a Run's trace."""

    __tablename__ = "steps"

    step_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("runs.run_id"))
    parent_step_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    node_name: Mapped[str | None] = mapped_column(Text)
    tool_name: Mapped[str | None] = mapped_column(Text)
    tool_args: Mapped[dict | None] = mapped_column(JSONB)
    output: Mapped[str | None] = mapped_column(Text)
    tokens: Mapped[int | None] = mapped_column()
    latency_ms: Mapped[int | None] = mapped_column()
    step_index: Mapped[int | None] = mapped_column()

    run: Mapped["Run"] = relationship(back_populates="steps")
