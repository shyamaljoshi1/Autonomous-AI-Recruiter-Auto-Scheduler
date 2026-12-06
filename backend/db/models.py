"""ORM models.

Module 1 owns `jobs`, `candidates` and `skill_aliases`. `applications` is defined
here too because Module 1's pipeline creates the row (stage = 'PARSED') that
Module 2's gatekeeper then updates. Module 2/3 add their own tables
(interviewers, interviewer_slots, interviews, notification_logs) in new migrations.
"""

import uuid
from datetime import datetime
from decimal import Decimal

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from backend.config import settings

EMBEDDING_DIM = settings.embedding_dim


class Base(DeclarativeBase):
    pass


class JobStatus:
    DRAFT = "DRAFT"
    PUBLISHED = "PUBLISHED"
    CLOSED = "CLOSED"


class ApplicationStage:
    APPLIED = "APPLIED"
    PARSED = "PARSED"
    PARSE_FAILED = "PARSE_FAILED"
    SCREENED = "SCREENED"
    SHORTLISTED = "SHORTLISTED"
    SCHEDULED = "SCHEDULED"
    WAITLISTED = "WAITLISTED"
    NOTIFIED = "NOTIFIED"


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    department: Mapped[str | None] = mapped_column(String(120))
    location: Mapped[str | None] = mapped_column(String(120))
    raw_description: Mapped[str] = mapped_column(Text, nullable=False)
    min_experience_years: Mapped[Decimal] = mapped_column(Numeric(4, 2), nullable=False, server_default=text("0.0"))
    mandatory_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    secondary_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    panel_size: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("2"))
    structured_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    status: Mapped[str] = mapped_column(String(32), nullable=False, server_default=text(f"'{JobStatus.DRAFT}'"))
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    applications: Mapped[list["Application"]] = relationship(back_populates="job", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_jobs_status", "status"),
        # HNSW builds fine on an empty table (ivfflat needs data to pick good centroids).
        Index(
            "idx_jobs_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class Candidate(Base):
    __tablename__ = "candidates"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    phone: Mapped[str | None] = mapped_column(String(50))
    location: Mapped[str | None] = mapped_column(String(120))
    resume_file_path: Mapped[str] = mapped_column(Text, nullable=False)
    raw_resume_text: Mapped[str] = mapped_column(Text, nullable=False)
    structured_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    experience_years: Mapped[Decimal] = mapped_column(Numeric(4, 2), nullable=False, server_default=text("0.0"))
    normalized_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, server_default=text("'{}'"))
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False, server_default=func.now())

    applications: Mapped[list["Application"]] = relationship(back_populates="candidate", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_candidates_skills", "normalized_skills", postgresql_using="gin"),
        Index(
            "idx_candidates_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class SkillAlias(Base):
    __tablename__ = "skill_aliases"

    alias: Mapped[str] = mapped_column(String(100), primary_key=True)
    canonical_name: Mapped[str] = mapped_column(String(100), nullable=False)


class Application(Base):
    __tablename__ = "applications"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))
    job_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False)
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False
    )
    gatekeeper_status: Mapped[str] = mapped_column(String(20), nullable=False, server_default=text("'PENDING'"))
    gatekeeper_reason: Mapped[str | None] = mapped_column(Text)
    embedding_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 4), server_default=text("0.0"))
    keyword_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 4), server_default=text("0.0"))
    final_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 4), server_default=text("0.0"))
    stage: Mapped[str] = mapped_column(String(32), nullable=False, server_default=text(f"'{ApplicationStage.APPLIED}'"))
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    job: Mapped[Job] = relationship(back_populates="applications")
    candidate: Mapped[Candidate] = relationship(back_populates="applications")

    __table_args__ = (
        UniqueConstraint("job_id", "candidate_id"),
        Index("idx_applications_ranking", "job_id", "gatekeeper_status", text("final_score DESC")),
    )
