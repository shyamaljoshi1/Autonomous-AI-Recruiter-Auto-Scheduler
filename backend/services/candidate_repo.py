"""Persistence for candidates + applications (upserts keyed on email and (job, candidate))."""

import uuid

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from backend.db.models import Application, ApplicationStage, Candidate


def upsert_candidate(
    db: Session,
    *,
    full_name: str,
    email: str,
    resume_file_path: str,
    raw_resume_text: str,
    structured_json: dict,
    experience_years: float,
    normalized_skills: list[str],
    embedding: list[float] | None,
    phone: str | None = None,
    location: str | None = None,
) -> uuid.UUID:
    """Insert a candidate, or refresh the existing one with the latest resume (email is unique)."""
    values = dict(
        full_name=full_name,
        email=email.strip().lower(),
        phone=phone,
        location=location,
        resume_file_path=resume_file_path,
        raw_resume_text=raw_resume_text,
        structured_json=structured_json,
        experience_years=experience_years,
        normalized_skills=normalized_skills,
        embedding=embedding,
    )
    stmt = insert(Candidate).values(**values)
    update_cols = {k: stmt.excluded[k] for k in values if k != "email"}
    stmt = stmt.on_conflict_do_update(index_elements=[Candidate.email], set_=update_cols).returning(Candidate.id)
    return db.execute(stmt).scalar_one()


def upsert_application(db: Session, *, job_id: uuid.UUID, candidate_id: uuid.UUID, stage: str) -> uuid.UUID:
    """Create the application, or reset it for re-screening when the candidate re-applies."""
    stmt = insert(Application).values(job_id=job_id, candidate_id=candidate_id, stage=stage)
    stmt = stmt.on_conflict_do_update(
        index_elements=[Application.job_id, Application.candidate_id],
        set_={
            "stage": stage,
            "gatekeeper_status": "PENDING",
            "gatekeeper_reason": None,
            "embedding_score": 0,
            "keyword_score": 0,
            "final_score": 0,
            "updated_at": stmt.excluded.updated_at,
        },
    ).returning(Application.id)
    return db.execute(stmt).scalar_one()


def list_applications_for_job(db: Session, job_id: uuid.UUID):
    stmt = (
        select(Application, Candidate)
        .join(Candidate, Candidate.id == Application.candidate_id)
        .where(Application.job_id == job_id)
        .order_by(Application.created_at.desc())
    )
    return db.execute(stmt).all()


__all__ = ["upsert_candidate", "upsert_application", "list_applications_for_job", "ApplicationStage"]
