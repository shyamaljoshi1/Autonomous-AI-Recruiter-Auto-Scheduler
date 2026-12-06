"""Module 2 screening, hybrid candidate ranking, shortlisting, and scheduled interviews endpoints."""

import logging
import uuid

from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.agents.scheduler_agent import cancel_interview, reschedule_interview
from backend.config import settings
from backend.db.models import (
    Application,
    ApplicationStage,
    Candidate,
    GatekeeperStatus,
    Interview,
    Interviewer,
    Job,
)
from backend.db.session import get_db
from backend.graphs.scheduling_graph import auto_schedule_qualified_applications, run_scheduling
from backend.schemas.module2 import (
    CandidateRankingItem,
    EvaluateJobRequest,
    EvaluateJobResponse,
    InterviewItem,
    InterviewRescheduleRequest,
    JobCandidatesResponse,
    JobInterviewsResponse,
    ShortlistRequest,
    ShortlistResponse,
    ShortlistResultItem,
)
from backend.services.google_sheet_sync import auto_sync_and_schedule_if_due
from backend.services.matcher import compute_keyword_score, score_application
from backend.services.screener import evaluate_application_gatekeeper

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/jobs", tags=["screening-and-scheduling"])


def _get_job_or_404(db: Session, job_id: uuid.UUID) -> Job:
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return job


def _normalized_default_weights() -> tuple[float, float]:
    w_emb = float(settings.weight_embedding)
    w_kw = float(settings.weight_keyword)
    total = w_emb + w_kw
    if total <= 0:
        return 0.60, 0.40
    return round(w_emb / total, 4), round(w_kw / total, 4)


def _build_ranking_item(app: Application, cand: Candidate, job: Job) -> CandidateRankingItem:
    cand_set = set(cand.normalized_skills or [])
    mandatory = list(job.mandatory_skills or [])
    secondary = list(job.secondary_skills or [])

    emb = float(app.embedding_score or 0.0)
    kw = float(app.keyword_score or 0.0)
    final = float(app.final_score or 0.0)
    w_emb, w_kw = _normalized_default_weights()

    breakdown = compute_keyword_score(
        candidate_skills=list(cand.normalized_skills or []),
        candidate_json=getattr(cand, "structured_json", None),
        job_mandatory_skills=mandatory,
        job_secondary_skills=secondary,
        job_json=getattr(job, "structured_json", None),
        job_raw_description=getattr(job, "raw_description", "") or "",
    )
    weighted_emb = round(w_emb * emb, 4)
    weighted_kw = round(w_kw * kw, 4)
    formula = f"({w_emb:.2f} × {emb:.4f}) + ({w_kw:.2f} × {kw:.4f}) = {weighted_emb:.4f} + {weighted_kw:.4f} = {final:.4f}"

    return CandidateRankingItem(
        application_id=app.id,
        candidate_id=cand.id,
        full_name=cand.full_name,
        email=cand.email,
        location=cand.location,
        experience_years=float(cand.experience_years or 0.0),
        normalized_skills=list(cand.normalized_skills or []),
        matched_mandatory_skills=[s for s in mandatory if s in cand_set],
        missing_mandatory_skills=[s for s in mandatory if s not in cand_set],
        matched_secondary_skills=[s for s in secondary if s in cand_set],
        gatekeeper_status=app.gatekeeper_status,
        gatekeeper_reason=app.gatekeeper_reason,
        embedding_score=emb,
        keyword_score=kw,
        core_skill_score=breakdown.core_score,
        secondary_skill_score=breakdown.secondary_score,
        domain_keyword_score=breakdown.domain_score,
        weighted_embedding_part=weighted_emb,
        weighted_keyword_part=weighted_kw,
        final_score=final,
        score_formula=formula,
        stage=app.stage,
        applied_at=app.created_at,
    )


def _build_interview_item(db: Session, iv: Interview, job: Job, cand: Candidate, stage: str) -> InterviewItem:
    panel = list(db.scalars(select(Interviewer).where(Interviewer.id.in_(iv.interviewer_ids))))
    by_id = {p.id: p for p in panel}
    ordered = [by_id[pid] for pid in iv.interviewer_ids if pid in by_id]
    return InterviewItem(
        interview_id=iv.id,
        application_id=iv.application_id,
        job_id=iv.job_id,
        job_title=job.title,
        candidate_id=iv.candidate_id,
        candidate_name=cand.full_name,
        candidate_email=cand.email,
        interviewer_ids=list(iv.interviewer_ids or []),
        interviewer_names=[p.name for p in ordered],
        interviewer_emails=[p.email for p in ordered],
        scheduled_date=iv.scheduled_date,
        start_time=iv.start_time,
        end_time=iv.end_time,
        meeting_link=iv.meeting_link,
        agent_notes=getattr(iv, "agent_notes", None),
        notification_status=iv.notification_status,
        stage=stage,
        created_at=iv.created_at,
    )


@router.post("/{job_id}/evaluate", response_model=EvaluateJobResponse)
def evaluate_job_applications(
    job_id: uuid.UUID,
    payload: EvaluateJobRequest | None = Body(default=None),
    db: Session = Depends(get_db),
) -> EvaluateJobResponse:
    _get_job_or_404(db, job_id)
    req = payload or EvaluateJobRequest()

    stmt = select(Application).where(
        Application.job_id == job_id,
        Application.stage != ApplicationStage.PARSE_FAILED,
    )
    if not req.re_evaluate:
        stmt = stmt.where(Application.gatekeeper_status == GatekeeperStatus.PENDING)

    apps = list(db.scalars(stmt))
    passed = 0
    rejected = 0
    for app in apps:
        gk = evaluate_application_gatekeeper(db, app.id)
        if gk.passed:
            score_application(
                db,
                app.id,
                weight_embedding=req.weight_embedding,
                weight_keyword=req.weight_keyword,
            )
            passed += 1
        else:
            rejected += 1

    db.commit()
    return EvaluateJobResponse(job_id=job_id, evaluated=len(apps), passed=passed, rejected=rejected)


@router.get("/{job_id}/candidates", response_model=JobCandidatesResponse)
def list_ranked_candidates(job_id: uuid.UUID, db: Session = Depends(get_db)) -> JobCandidatesResponse:
    job = _get_job_or_404(db, job_id)
    rows = db.execute(
        select(Application, Candidate)
        .join(Candidate, Candidate.id == Application.candidate_id)
        .where(Application.job_id == job_id)
        .order_by(Application.final_score.desc(), Application.created_at.asc())
    ).all()

    # Auto-evaluate any legacy/unscreened PENDING applications so recruiter always sees live results.
    pending_apps = [
        app for app, _ in rows
        if app.gatekeeper_status == GatekeeperStatus.PENDING and app.stage != ApplicationStage.PARSE_FAILED
    ]
    if pending_apps:
        for app in pending_apps:
            gk = evaluate_application_gatekeeper(db, app.id)
            if gk.passed:
                score_application(db, app.id)
        db.commit()

    passed: list[CandidateRankingItem] = []
    rejected: list[CandidateRankingItem] = []
    other: list[CandidateRankingItem] = []
    for app, cand in rows:
        item = _build_ranking_item(app, cand, job)
        if app.gatekeeper_status == GatekeeperStatus.PASS:
            passed.append(item)
        elif app.gatekeeper_status == GatekeeperStatus.REJECT:
            rejected.append(item)
        else:
            other.append(item)

    passed.sort(key=lambda c: (-c.final_score, c.applied_at))

    w_emb, w_kw = _normalized_default_weights()
    return JobCandidatesResponse(
        job_id=job.id,
        job_title=job.title,
        min_experience_years=float(job.min_experience_years or 0.0),
        mandatory_skills=list(job.mandatory_skills or []),
        weight_embedding=w_emb,
        weight_keyword=w_kw,
        passed_candidates=passed,
        rejected_candidates=rejected,
        other_candidates=other,
    )


@router.post("/{job_id}/shortlist", response_model=ShortlistResponse)
def shortlist_and_schedule(
    job_id: uuid.UUID,
    payload: ShortlistRequest,
    db: Session = Depends(get_db),
) -> ShortlistResponse:
    job = _get_job_or_404(db, job_id)

    rows = db.execute(
        select(Application, Candidate)
        .join(Candidate, Candidate.id == Application.candidate_id)
        .where(Application.job_id == job_id, Application.id.in_(payload.application_ids))
        .order_by(Application.final_score.desc(), Application.created_at.asc())
    ).all()

    found_ids = {app.id for app, _ in rows}
    missing = [str(aid) for aid in payload.application_ids if aid not in found_ids]
    if missing:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Applications not found for this job: {', '.join(missing)}")

    # Ensure no rejected or unparsed candidate is shortlisted
    for app, cand in rows:
        if app.stage == ApplicationStage.PARSE_FAILED or app.gatekeeper_status == GatekeeperStatus.REJECT:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f"Candidate '{cand.full_name}' failed deterministic screening and cannot be shortlisted.",
            )
        if app.stage in (ApplicationStage.APPLIED, ApplicationStage.PARSED, ApplicationStage.SCREENED, ApplicationStage.WAITLISTED):
            app.stage = ApplicationStage.SHORTLISTED

    db.commit()

    results: list[ShortlistResultItem] = []
    scheduled_count = 0
    waitlisted_count = 0
    latest_sheet_path: str | None = None

    for app, cand in rows:
        final_state = run_scheduling(
            {
                "job_id": str(job.id),
                "application_id": str(app.id),
                "candidate_id": str(cand.id),
                "meeting_base_url": payload.meeting_base_url,
            }
        )
        iv_item: InterviewItem | None = None
        if final_state.get("interview_id"):
            scheduled_count += 1
            latest_sheet_path = final_state.get("sheet_path") or latest_sheet_path
            iv = db.get(Interview, uuid.UUID(final_state["interview_id"]))
            refreshed_app = db.get(Application, app.id)
            if iv and refreshed_app:
                iv_item = _build_interview_item(db, iv, job, cand, refreshed_app.stage)
        else:
            waitlisted_count += 1

        results.append(
            ShortlistResultItem(
                application_id=app.id,
                candidate_id=cand.id,
                candidate_name=cand.full_name,
                status=final_state.get("status", ApplicationStage.WAITLISTED),
                reason=final_state.get("reason"),
                interview=iv_item,
            )
        )

    return ShortlistResponse(
        job_id=job.id,
        scheduled_count=scheduled_count,
        waitlisted_count=waitlisted_count,
        results=results,
        latest_sheet_path=latest_sheet_path,
    )


@router.post("/{job_id}/auto-schedule", response_model=ShortlistResponse)
def auto_schedule_job(job_id: uuid.UUID, db: Session = Depends(get_db)) -> ShortlistResponse:
    """Automatically run the LLM Scheduling Agent for all unscheduled PASS candidates of a job."""
    job = _get_job_or_404(db, job_id)
    sched_rows = auto_schedule_qualified_applications(db, job_id=job_id)

    results: list[ShortlistResultItem] = []
    scheduled_count = 0
    waitlisted_count = 0
    latest_sheet_path: str | None = None

    for item in sched_rows:
        app_uuid = uuid.UUID(item["application_id"])
        cand_uuid = uuid.UUID(item["candidate_id"])
        iv_item: InterviewItem | None = None
        if item.get("interview_id"):
            scheduled_count += 1
            latest_sheet_path = item.get("sheet_path") or latest_sheet_path
            iv = db.get(Interview, uuid.UUID(item["interview_id"]))
            cand = db.get(Candidate, cand_uuid)
            refreshed_app = db.get(Application, app_uuid)
            if iv and cand and refreshed_app:
                iv_item = _build_interview_item(db, iv, job, cand, refreshed_app.stage)
        else:
            waitlisted_count += 1

        results.append(
            ShortlistResultItem(
                application_id=app_uuid,
                candidate_id=cand_uuid,
                candidate_name=item.get("candidate_name", ""),
                status=item.get("status", ApplicationStage.WAITLISTED),
                reason=item.get("reason"),
                interview=iv_item,
            )
        )

    return ShortlistResponse(
        job_id=job.id,
        scheduled_count=scheduled_count,
        waitlisted_count=waitlisted_count,
        results=results,
        latest_sheet_path=latest_sheet_path,
    )


@router.get("/{job_id}/interviews", response_model=JobInterviewsResponse)
def list_job_interviews(job_id: uuid.UUID, db: Session = Depends(get_db)) -> JobInterviewsResponse:
    job = _get_job_or_404(db, job_id)
    try:
        auto_sync_and_schedule_if_due(db, min_interval_seconds=2.0)
    except Exception as exc:
        logger.warning("On-demand Google Sheet auto-sync skipped: %s", exc)

    iv_rows = db.execute(
        select(Interview, Candidate, Application)
        .join(Candidate, Candidate.id == Interview.candidate_id)
        .join(Application, Application.id == Interview.application_id)
        .where(Interview.job_id == job_id)
        .order_by(Interview.scheduled_date.asc(), Interview.start_time.asc())
    ).all()
    scheduled = [_build_interview_item(db, iv, job, cand, app.stage) for iv, cand, app in iv_rows]

    wait_rows = db.execute(
        select(Application, Candidate)
        .join(Candidate, Candidate.id == Application.candidate_id)
        .where(Application.job_id == job_id, Application.stage == ApplicationStage.WAITLISTED)
        .order_by(Application.final_score.desc(), Application.created_at.asc())
    ).all()
    waitlisted = [_build_ranking_item(app, cand, job) for app, cand in wait_rows]

    return JobInterviewsResponse(
        job_id=job.id,
        job_title=job.title,
        scheduled_interviews=scheduled,
        waitlisted_candidates=waitlisted,
    )


@router.patch("/{job_id}/interviews/{interview_id}", response_model=InterviewItem)
def reschedule_job_interview(
    job_id: uuid.UUID,
    interview_id: uuid.UUID,
    payload: InterviewRescheduleRequest,
    db: Session = Depends(get_db),
) -> InterviewItem:
    job = _get_job_or_404(db, job_id)
    iv = db.get(Interview, interview_id)
    if not iv or iv.job_id != job_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Interview not found for this job")

    try:
        updated_iv, _ = reschedule_interview(
            db,
            interview_id=interview_id,
            new_date=payload.scheduled_date,
            new_start_time=payload.start_time,
            new_end_time=payload.end_time,
            meeting_link=payload.meeting_link,
        )
        db.commit()
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    cand = db.get(Candidate, updated_iv.candidate_id)
    app = db.get(Application, updated_iv.application_id)
    return _build_interview_item(db, updated_iv, job, cand, app.stage if app else ApplicationStage.SCHEDULED)


@router.delete("/{job_id}/interviews/{interview_id}", status_code=status.HTTP_200_OK)
def cancel_job_interview(
    job_id: uuid.UUID,
    interview_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> dict:
    _get_job_or_404(db, job_id)
    iv = db.get(Interview, interview_id)
    if not iv or iv.job_id != job_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Interview not found for this job")

    try:
        sheet_path = cancel_interview(db, interview_id)
        db.commit()
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    return {"status": "cancelled", "interview_id": str(interview_id), "latest_sheet_path": sheet_path}

