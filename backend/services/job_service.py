"""Job Description creation: parse JD -> canonical JSON, normalize skills, embed, persist.

The recruiter's form fields (mandatory skills, min experience) are authoritative hard
constraints; the parser only enriches the profile (secondary skills, summary, etc.).
"""

import logging
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.agents.parser_agent import ParseError, parse_document
from backend.db.models import Job, JobStatus
from backend.schemas.canonical import CanonicalProfile, JobCreate
from backend.services.embeddings import embed_profile
from backend.services.skill_normalizer import normalize_skills

logger = logging.getLogger(__name__)


@dataclass
class JobCreateResult:
    job: Job
    warnings: list[str] = field(default_factory=list)


def _parse_jd(payload: JobCreate, warnings: list[str]) -> tuple[CanonicalProfile, str]:
    feedback = None
    for attempt in (1, 2):
        try:
            result = parse_document(
                payload.raw_description, "job_description", title_hint=payload.title, feedback=feedback
            )
            return result.profile, result.provider
        except ParseError as exc:
            feedback = str(exc)
            warnings.append(f"JD parse attempt {attempt} failed: {str(exc)[:300]}")
    # The recruiter's form already carries every hard constraint; fall back to it.
    logger.warning("JD parse failed twice, building profile from form fields only")
    return (
        CanonicalProfile(entity_type="job_description", title_or_role=payload.title, summary_text=payload.raw_description[:600]),
        "form_fallback",
    )


def create_job(db: Session, payload: JobCreate) -> JobCreateResult:
    warnings: list[str] = []
    profile, provider = _parse_jd(payload, warnings)

    mandatory = normalize_skills(payload.mandatory_skills)
    extracted = normalize_skills(profile.core_skills + profile.secondary_skills)
    secondary = [s for s in normalize_skills(payload.secondary_skills) + extracted if s not in mandatory]
    secondary = list(dict.fromkeys(secondary))

    profile.title_or_role = payload.title
    profile.location = payload.location or profile.location
    profile.core_skills = mandatory
    profile.secondary_skills = secondary
    profile.total_experience_years = payload.min_experience_years
    profile.experience_details = []  # a JD has no work history of its own

    structured = profile.model_dump()
    structured["parse_provider"] = provider

    try:
        vector = embed_profile(profile)
    except Exception as exc:
        logger.exception("JD embedding failed")
        vector = None
        warnings.append(f"EMBEDDING_FAILED: {exc}")

    job = Job(
        title=payload.title,
        department=payload.department,
        location=payload.location,
        raw_description=payload.raw_description,
        min_experience_years=payload.min_experience_years,
        mandatory_skills=mandatory,
        secondary_skills=secondary,
        panel_size=payload.panel_size,
        structured_json=structured,
        embedding=vector,
        status=JobStatus.PUBLISHED if payload.publish else JobStatus.DRAFT,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return JobCreateResult(job=job, warnings=warnings)
