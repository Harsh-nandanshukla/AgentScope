"""SQLAlchemy database foundation for AgentScope.

Phase 2 scope only: Engine, declarative Base, session factory, and a
context-manager helper for obtaining sessions. No ORM models, no table
creation, and no queries here — those come later (models.py, and the
Postgres-writing half of ingest.py), once the runs/steps schema exists.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from agent.config import settings

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """Shared declarative base class for all future ORM models."""


@contextmanager
def get_session() -> Iterator[Session]:
    """Yield a database session, committing on success and rolling back on error.

    The session is always closed on exit, regardless of outcome.
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
