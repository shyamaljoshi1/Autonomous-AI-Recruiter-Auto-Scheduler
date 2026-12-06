"""Pydantic schemas for Module 2: screening, hybrid ranking, sheet sync, and scheduling."""

import uuid
from datetime import date, datetime, time
from typing import List, Optional

from pydantic import BaseModel, Field


class EvaluateJobRequest(BaseModel):
    weight_embedding: Optional[float] = Field(None, ge=0.0, le=1.0)
    weight_keyword: Optional[float] = Field(None, ge=0.0, le=1.0)
    re_evaluate: bool = False


class EvaluateJobResponse(BaseModel):
    job_id: uuid.UUID
    evaluated: int
    passed: int
    rejected: int


class CandidateRankingItem(BaseModel):
    application_id: uuid.UUID
    candidate_id: uuid.UUID
    full_name: str
    email: str
    location: Optional[str] = None
    experience_years: float
    normalized_skills: List[str] = Field(default_factory=list)
    matched_mandatory_skills: List[str] = Field(default_factory=list)
    missing_mandatory_skills: List[str] = Field(default_factory=list)
    matched_secondary_skills: List[str] = Field(default_factory=list)
    gatekeeper_status: str
    gatekeeper_reason: Optional[str] = None
    embedding_score: float = 0.0
    keyword_score: float = 0.0
    core_skill_score: float = 0.0
    secondary_skill_score: float = 0.0
    domain_keyword_score: float = 0.0
    weighted_embedding_part: float = 0.0
    weighted_keyword_part: float = 0.0
    final_score: float = 0.0
    score_formula: str = ""
    stage: str
    applied_at: datetime


class JobCandidatesResponse(BaseModel):
    job_id: uuid.UUID
    job_title: str
    min_experience_years: float
    mandatory_skills: List[str] = Field(default_factory=list)
    weight_embedding: float = 0.60
    weight_keyword: float = 0.40
    passed_candidates: List[CandidateRankingItem] = Field(default_factory=list)
    rejected_candidates: List[CandidateRankingItem] = Field(default_factory=list)
    other_candidates: List[CandidateRankingItem] = Field(default_factory=list)


class SheetUploadResponse(BaseModel):
    batch_id: uuid.UUID
    rows_read: int
    interviewers_upserted: int
    slots_upserted: int
    preserved_booked: int
    warnings: List[str] = Field(default_factory=list)
    latest_sheet_path: str


class InterviewerSlotItem(BaseModel):
    slot_id: uuid.UUID
    interviewer_id: uuid.UUID
    emp_id: str
    name: str
    email: str
    expertise_skills: List[str] = Field(default_factory=list)
    slot_date: date
    start_time: time
    end_time: time
    status: str


class ShortlistRequest(BaseModel):
    application_ids: List[uuid.UUID] = Field(..., min_length=1)
    meeting_base_url: Optional[str] = None


class InterviewItem(BaseModel):
    interview_id: uuid.UUID
    application_id: uuid.UUID
    job_id: uuid.UUID
    job_title: str
    candidate_id: uuid.UUID
    candidate_name: str
    candidate_email: str
    interviewer_ids: List[uuid.UUID]
    interviewer_names: List[str]
    interviewer_emails: List[str]
    scheduled_date: date
    start_time: time
    end_time: time
    meeting_link: Optional[str] = None
    agent_notes: Optional[str] = None
    notification_status: str
    stage: str
    created_at: datetime


class ShortlistResultItem(BaseModel):
    application_id: uuid.UUID
    candidate_id: uuid.UUID
    candidate_name: str
    status: str
    reason: Optional[str] = None
    interview: Optional[InterviewItem] = None


class ShortlistResponse(BaseModel):
    job_id: uuid.UUID
    scheduled_count: int
    waitlisted_count: int
    results: List[ShortlistResultItem] = Field(default_factory=list)
    latest_sheet_path: Optional[str] = None


class JobInterviewsResponse(BaseModel):
    job_id: uuid.UUID
    job_title: str
    scheduled_interviews: List[InterviewItem] = Field(default_factory=list)
    waitlisted_candidates: List[CandidateRankingItem] = Field(default_factory=list)


class GoogleSheetConnectRequest(BaseModel):
    sheet_url: str = Field(..., min_length=15)
    worksheet_name: Optional[str] = Field(None, max_length=120)
    sync_immediately: bool = True
    auto_schedule_qualified: bool = True


class GoogleSheetStatusResponse(BaseModel):
    connected: bool
    sheet_url: Optional[str] = None
    spreadsheet_id: Optional[str] = None
    worksheet_name: Optional[str] = None
    gid: Optional[str] = None
    write_access_configured: bool = False
    service_account_email: Optional[str] = None
    last_synced_at: Optional[datetime] = None
    last_sync_status: Optional[str] = None
    last_sync_message: Optional[str] = None
    upload_summary: Optional[SheetUploadResponse] = None
    auto_scheduled_count: int = 0
    auto_waitlisted_count: int = 0


class SlotStatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(AVAILABLE|BLOCKED)$")


class InterviewRescheduleRequest(BaseModel):
    scheduled_date: date
    start_time: time
    end_time: time
    meeting_link: Optional[str] = None


