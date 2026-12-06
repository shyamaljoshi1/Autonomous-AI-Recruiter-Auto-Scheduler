"""Unified Canonical JSON schema (resumes + job descriptions) and API schemas."""

import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


# ---------------------------------------------------------------------------
# Canonical profile (shared by resumes and JDs)
# ---------------------------------------------------------------------------
class WorkExperienceItem(BaseModel):
    role: str
    company: Optional[str] = None
    start_date: Optional[str] = Field(None, description="YYYY-MM format")
    end_date: Optional[str] = Field(None, description="YYYY-MM or 'PRESENT'")
    domain: Optional[str] = None
    employment_type: Optional[str] = Field(
        None, description="full_time | part_time | internship | contract | freelance"
    )
    highlights: List[str] = Field(default_factory=list)


class EducationItem(BaseModel):
    degree: str
    field_of_study: Optional[str] = None
    institution: Optional[str] = None
    graduation_year: Optional[int] = None


class CanonicalProfile(BaseModel):
    entity_type: str = Field(..., pattern="^(resume|job_description)$")
    title_or_role: str
    location: Optional[str] = None
    total_experience_years: float = 0.0
    core_skills: List[str] = Field(default_factory=list)
    secondary_skills: List[str] = Field(default_factory=list)
    education: List[EducationItem] = Field(default_factory=list)
    experience_details: List[WorkExperienceItem] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    summary_text: str = ""


class LLMExtraction(BaseModel):
    """The subset of CanonicalProfile the LLM is asked to fill.

    `entity_type` is set by the caller and `total_experience_years` is computed
    deterministically (never trust an LLM with arithmetic), so neither is requested.
    Kept free of regex patterns / defaults-heavy constructs so it works with strict
    structured-output modes of both Gemini and OpenAI.
    """

    title_or_role: str
    location: Optional[str] = None
    core_skills: List[str]
    secondary_skills: List[str]
    education: List[EducationItem]
    experience_details: List[WorkExperienceItem]
    projects: List[str]
    summary_text: str
    stated_min_experience_years: Optional[float] = Field(
        None, description="JDs only: minimum years of experience explicitly required by the posting"
    )

    def to_canonical(self, entity_type: str) -> CanonicalProfile:
        data = self.model_dump(exclude={"stated_min_experience_years"})
        return CanonicalProfile(entity_type=entity_type, **data)


# ---------------------------------------------------------------------------
# API schemas
# ---------------------------------------------------------------------------
class JobCreate(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    department: Optional[str] = Field(None, max_length=120)
    location: Optional[str] = Field(None, max_length=120)
    raw_description: str = Field(..., min_length=20)
    min_experience_years: float = Field(0.0, ge=0, le=60)
    mandatory_skills: List[str] = Field(..., min_length=1)
    secondary_skills: List[str] = Field(default_factory=list)
    panel_size: int = Field(2, ge=1, le=10)
    publish: bool = False

    @field_validator("mandatory_skills", "secondary_skills")
    @classmethod
    def _strip_empty(cls, v: List[str]) -> List[str]:
        return [s.strip() for s in v if s and s.strip()]


class JobSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    department: Optional[str] = None
    location: Optional[str] = None
    min_experience_years: float
    mandatory_skills: List[str]
    secondary_skills: List[str] = Field(default_factory=list)
    panel_size: int
    status: str
    created_at: datetime


class JobResponse(JobSummary):
    raw_description: str
    structured_json: dict
    has_embedding: bool = False


class ApplicationResponse(BaseModel):
    application_id: Optional[uuid.UUID] = None
    candidate_id: Optional[uuid.UUID] = None
    job_id: uuid.UUID
    stage: str
    experience_years: float = 0.0
    normalized_skills: List[str] = Field(default_factory=list)
    resume_file_path: Optional[str] = None
    parse_provider: Optional[str] = None
    errors: List[str] = Field(default_factory=list)


class SeedResumesRequest(BaseModel):
    dataset_name: str = "Dhanashri-D/resume-dataset"
    limit: int = Field(10, ge=1, le=200)
    job_id: uuid.UUID
    split: str = "train"


class SeedResumesResponse(BaseModel):
    dataset_name: str
    requested: int
    processed: int
    parsed: int
    failed: int
    results: List[ApplicationResponse]


class CandidateContact(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=255)
    email: EmailStr
