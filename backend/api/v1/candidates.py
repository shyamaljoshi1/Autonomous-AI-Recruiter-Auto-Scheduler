"""Candidate lookup, resume download links, and Hugging Face dataset seeding."""

import hashlib
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db.models import Application, Candidate, Job, JobStatus
from backend.db.session import get_db
from backend.graphs.screening_graph import run_full_screening
from backend.schemas.canonical import ApplicationResponse, SeedResumesRequest, SeedResumesResponse
from backend.services import storage
from backend.services.extractor import load_hf_resumes

router = APIRouter(tags=["candidates"])


@router.get("/candidates/{candidate_id}")
def get_candidate(candidate_id: uuid.UUID, db: Session = Depends(get_db)) -> dict:
    cand = db.get(Candidate, candidate_id)
    if not cand:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Candidate not found")
    return {
        "id": str(cand.id),
        "full_name": cand.full_name,
        "email": cand.email,
        "location": cand.location,
        "experience_years": float(cand.experience_years),
        "normalized_skills": cand.normalized_skills,
        "structured_json": cand.structured_json,
        "resume_file_path": cand.resume_file_path,
        "has_embedding": cand.embedding is not None,
        "created_at": cand.created_at.isoformat(),
    }


@router.get("/candidates/{candidate_id}/resume-url")
def get_resume_url(candidate_id: uuid.UUID, db: Session = Depends(get_db)) -> dict:
    cand = db.get(Candidate, candidate_id)
    if not cand:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Candidate not found")
    url = storage.resume_url(cand.resume_file_path)
    if not url:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Resume is not stored in object storage")
    return {"url": url, "expires_in": 3600}


@router.get("/candidates")
def candidate_status(email: str = Query(..., min_length=3), db: Session = Depends(get_db)) -> list[dict]:
    """Candidate Portal status tracker: every application for this email."""
    rows = db.execute(
        select(Application, Job)
        .join(Candidate, Candidate.id == Application.candidate_id)
        .join(Job, Job.id == Application.job_id)
        .where(Candidate.email == email.strip().lower())
        .order_by(Application.created_at.desc())
    ).all()
    return [
        {"job_id": str(job.id), "job_title": job.title, "stage": app.stage, "applied_at": app.created_at.isoformat()}
        for app, job in rows
    ]


@router.post("/datasets/seed-resumes", response_model=SeedResumesResponse)
def seed_resumes(req: SeedResumesRequest, db: Session = Depends(get_db)) -> SeedResumesResponse:
    """Batch-ingest resumes from a Hugging Face dataset through the ScreeningGraph (testing only)."""
    job = db.get(Job, req.job_id)
    if not job:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    if job.status != JobStatus.PUBLISHED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Publish the job before seeding applications")

    try:
        rows = load_hf_resumes(
            req.dataset_name, req.limit, req.split, token=settings.hf_token, max_chars=settings.llm_max_input_chars
        )
    except Exception as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Could not load dataset: {exc}") from exc

    slug = hashlib.sha1(req.dataset_name.encode()).hexdigest()[:8]
    results: list[ApplicationResponse] = []
    for row in rows:
        idx = row["index"]
        final = run_full_screening(
            {
                "job_id": str(job.id),
                "full_name": f"HF Candidate {slug}-{idx}" + (f" ({row['category']})" if row.get("category") else ""),
                "email": f"hf-{slug}-{idx}@seed.example.com",
                "resume_filename": f"{idx}.txt",
                "resume_file_path": f"hf://{req.dataset_name}/{req.split}/{idx}",
                "raw_resume_text": row["text"],
            }
        )
        results.append(
            ApplicationResponse(
                application_id=final.get("application_id"),
                candidate_id=final.get("candidate_id"),
                job_id=job.id,
                stage=final.get("stage", "APPLIED"),
                experience_years=final.get("experience_years", 0.0),
                normalized_skills=final.get("normalized_skills", []),
                resume_file_path=final.get("resume_file_path"),
                parse_provider=final.get("parse_provider"),
                errors=final.get("errors", []),
            )
        )
    parsed = sum(r.stage in ("PARSED", "SCREENED") for r in results)
    return SeedResumesResponse(
        dataset_name=req.dataset_name,
        requested=req.limit,
        processed=len(results),
        parsed=parsed,
        failed=len(results) - parsed,
        results=results,
    )
