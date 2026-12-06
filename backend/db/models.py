"""ORM models.

Module 1 owns `jobs`, `candidates` and `skill_aliases`. `applications` is defined
here too because Module 1's pipeline creates the row (stage = 'PARSED') that
Module 2's gatekeeper then updates. Module 2/3 add their own tables
(interviewers, interviewer_slots, interviews, notification_logs) in new migrations.
"""

import uuid
from datetime import date, datetime, time
from decimal import Decimal

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Date,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    Time,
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


class GatekeeperStatus:
    PENDING = "PENDING"
    PASS = "PASS"
    REJECT = "REJECT"


class SlotStatus:
    AVAILABLE = "AVAILABLE"
    BOOKED = "BOOKED"
    BLOCKED = "BLOCKED"


class NotificationStatus:
    PENDING = "PENDING"
    SENT = "SENT"
    FAILED = "FAILED"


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


class Interviewer(Base):
    __tablename__ = "interviewers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))
    external_emp_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    expertise_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, server_default=text("'{}'"))

    slots: Mapped[list["InterviewerSlot"]] = relationship(back_populates="interviewer", cascade="all, delete-orphan")


class InterviewerSlot(Base):
    __tablename__ = "interviewer_slots"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))
    interviewer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("interviewers.id", ondelete="CASCADE"), nullable=False
    )
    slot_date: Mapped[date] = mapped_column(Date, nullable=False)
    start_time: Mapped[time] = mapped_column(Time, nullable=False)
    end_time: Mapped[time] = mapped_column(Time, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default=text(f"'{SlotStatus.AVAILABLE}'"))
    sheet_batch_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)

    interviewer: Mapped[Interviewer] = relationship(back_populates="slots")

    __table_args__ = (
        UniqueConstraint("interviewer_id", "slot_date", "start_time", "end_time"),
        Index("idx_slots_lookup", "slot_date", "start_time", "status"),
    )


class Interview(Base):
    __tablename__ = "interviews"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))
    application_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("applications.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    job_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False)
    candidate_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("candidates.id"), nullable=False)
    interviewer_ids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(UUID(as_uuid=True)), nullable=False)
    slot_ids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(UUID(as_uuid=True)), nullable=False)
    scheduled_date: Mapped[date] = mapped_column(Date, nullable=False)
    start_time: Mapped[time] = mapped_column(Time, nullable=False)
    end_time: Mapped[time] = mapped_column(Time, nullable=False)
    meeting_link: Mapped[str | None] = mapped_column(Text)
    agent_notes: Mapped[str | None] = mapped_column(Text)
    notification_status: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default=text(f"'{NotificationStatus.PENDING}'")
    )
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False, server_default=func.now())

    application: Mapped[Application] = relationship()
    job: Mapped[Job] = relationship()
    candidate: Mapped[Candidate] = relationship()


class GoogleSheetConfig(Base):
    __tablename__ = "google_sheet_configs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))
    sheet_url: Mapped[str] = mapped_column(Text, nullable=False)
    spreadsheet_id: Mapped[str] = mapped_column(String(128), nullable=False)
    worksheet_name: Mapped[str | None] = mapped_column(String(120))
    gid: Mapped[str | None] = mapped_column(String(32))
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    last_synced_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    last_sync_status: Mapped[str] = mapped_column(String(32), nullable=False, server_default=text("'CONNECTED'"))
    last_sync_message: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )
