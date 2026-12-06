"""SQLAlchemy engine & session factory.

The app uses Neon's *pooled* connection string (PgBouncer in transaction mode).
psycopg 3 server-side prepared statements are disabled (`prepare_threshold=None`)
so statements never leak across pooled backends.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.config import settings

engine = create_engine(
    settings.sqlalchemy_url,
    pool_pre_ping=True,  # Neon computes scale to zero; drop stale connections transparently
    pool_size=5,
    max_overflow=5,
    pool_recycle=300,
    connect_args={"prepare_threshold": None},
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope for scripts and graph nodes."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
