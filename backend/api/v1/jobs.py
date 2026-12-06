"""Module 1 job endpoints: create / publish / list JDs and apply with a resume."""

import logging
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db.models import Application, GatekeeperStatus, Job, JobStatus
from backend.db.session import get_db
from backend.graphs.scheduling_graph import auto_schedule_qualified_applications
from backend.graphs.screening_graph import run_full_screening

logger = logging.getLogger(__name__)
from backend.schemas.canonical import ApplicationResponse, CandidateContact, JobCreate, JobResponse, JobSummary
from backend.services import storage
from backend.services.candidate_repo import list_applications_for_job
from backend.services.extractor import SUPPORTED_EXTENSIONS
from backend.services.job_service import create_job

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _job_response(job: Job, warnings: list[str] | None = None) -> dict:
    data = JobResponse.model_validate(
        {**{c.name: getattr(job, c.name) for c in Job.__table__.columns if c.name != "embedding"},
         "has_embedding": job.embedding is not None}
    ).model_dump(mode="json")
    if warnings:
        data["warnings"] = warnings
    return data


def _get_job(db: Session, job_id: uuid.UUID) -> Job:
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return job


@router.post("", status_code=status.HTTP_201_CREATED)
def create_job_endpoint(payload: JobCreate, db: Session = Depends(get_db)) -> dict:
    result = create_job(db, payload)
    return _job_response(result.job, result.warnings)


@router.patch("/{job_id}/publish")
def publish_job(job_id: uuid.UUID, db: Session = Depends(get_db)) -> dict:
    job = _get_job(db, job_id)
    if job.status == JobStatus.CLOSED:
        raise HTTPException(status.HTTP_409_CONFLICT, "A closed job cannot be republished")
    job.status = JobStatus.PUBLISHED
    db.commit()
    db.refresh(job)
    return _job_response(job)


@router.patch("/{job_id}/close")
def close_job(job_id: uuid.UUID, db: Session = Depends(get_db)) -> dict:
    job = _get_job(db, job_id)
    job.status = JobStatus.CLOSED
    db.commit()
    db.refresh(job)
    return _job_response(job)


@router.get("", response_model=list[JobSummary])
def list_jobs(
    status_filter: str | None = Query(None, alias="status", pattern="^(DRAFT|PUBLISHED|CLOSED)$"),
    db: Session = Depends(get_db),
) -> list[Job]:
    stmt = select(Job).order_by(Job.created_at.desc())
    if status_filter:
        stmt = stmt.where(Job.status == status_filter)
    return list(db.scalars(stmt))


@router.get("/{job_id}")
def get_job(job_id: uuid.UUID, db: Session = Depends(get_db)) -> dict:
    return _job_response(_get_job(db, job_id))


@router.post("/{job_id}/apply", response_model=ApplicationResponse, status_code=status.HTTP_201_CREATED)
def apply_to_job(
    job_id: uuid.UUID,
    full_name: str = Form(...),
    email: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> ApplicationResponse:
    try:
        contact = CandidateContact(full_name=full_name, email=email)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False)) from exc

    job = _get_job(db, job_id)
    if job.status != JobStatus.PUBLISHED:
        raise HTTPException(status.HTTP_409_CONFLICT, "This job is not accepting applications")

    filename = file.filename or "resume"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Upload a {', '.join(sorted(SUPPORTED_EXTENSIONS))} file")
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Resume exceeds the upload size limit")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty file")

    resume_uri = storage.save_resume(filename, data)
    final = run_full_screening(
        {
            "job_id": str(job.id),
            "full_name": contact.full_name.strip(),
            "email": str(contact.email).lower(),
            "resume_filename": filename,
            "resume_file_path": resume_uri,
        }
    )

    stage = final.get("stage", "APPLIED")
    if final.get("gatekeeper_status") == GatekeeperStatus.PASS and final.get("application_id"):
        try:
            sched_results = auto_schedule_qualified_applications(db, job_id=job.id)
            for item in sched_results:
                if item.get("application_id") == final["application_id"]:
                    stage = item.get("status", stage)
                    break
            else:
                refreshed = db.get(Application, uuid.UUID(final["application_id"]))
                if refreshed:
                    stage = refreshed.stage
        except Exception as exc:
            logger.warning("Auto-scheduling on apply skipped: %s", exc)

    return ApplicationResponse(
        application_id=final.get("application_id"),
        candidate_id=final.get("candidate_id"),
        job_id=job.id,
        stage=stage,
        experience_years=final.get("experience_years", 0.0),
        normalized_skills=final.get("normalized_skills", []),
        resume_file_path=resume_uri,
        parse_provider=final.get("parse_provider"),
        errors=final.get("errors", []),
    )


@router.get("/{job_id}/applications")
def list_job_applications(job_id: uuid.UUID, db: Session = Depends(get_db)) -> list[dict]:
    _get_job(db, job_id)
    return [
        {
            "application_id": str(app.id),
            "candidate_id": str(cand.id),
            "full_name": cand.full_name,
            "email": cand.email,
            "stage": app.stage,
            "gatekeeper_status": app.gatekeeper_status,
            "gatekeeper_reason": app.gatekeeper_reason,
            "embedding_score": float(app.embedding_score or 0),
            "keyword_score": float(app.keyword_score or 0),
            "final_score": float(app.final_score or 0),
            "experience_years": float(cand.experience_years),
            "normalized_skills": cand.normalized_skills,
            "applied_at": app.created_at.isoformat(),
        }
        for app, cand in list_applications_for_job(db, job_id)
    ]
