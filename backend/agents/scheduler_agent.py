"""AI Agent-Based Auto-Scheduler domain logic.

Combines an LLM Scheduling Agent (for panel & slot reasoning, workload balancing,
and waitlist recommendations) with deterministic PostgreSQL atomic slot locking
(`SELECT ... FOR UPDATE SKIP LOCKED`) and automatic Google Sheet synchronization.
"""

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import date, time
from typing import List

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db.models import (
    Application,
    ApplicationStage,
    Candidate,
    Interview,
    Interviewer,
    InterviewerSlot,
    Job,
    NotificationStatus,
    SlotStatus,
)
from backend.services.sheet_sync import export_latest_sheet
from backend.services.skill_normalizer import normalize_skills

logger = logging.getLogger(__name__)


class _LLMScheduleDecision(BaseModel):
    selected_option_index: int = Field(0, description="0-based index of the chosen slot option")
    preferred_interviewer_emp_ids: List[str] = Field(
        default_factory=list,
        description="emp_id values of the chosen interviewers from the selected option",
    )
    reasoning: str = Field(..., description="Concise explanation of why this panel and slot fit best")


class _LLMWaitlistAdvice(BaseModel):
    reason: str = Field(..., description="Actionable HR explanation for why no common slot matched")


@dataclass(frozen=True)
class CommonSlotCandidate:
    slot_date: date
    start_time: time
    end_time: time
    available_count: int
    primary_match_count: int


def find_qualified_interviewers(db: Session, job: Job) -> tuple[list[uuid.UUID], list[uuid.UUID]]:
    """Return (primary_matched_ids, all_candidate_ids) ordered by skill overlap DESC.

    `primary_matched_ids` contains interviewers whose normalized `expertise_skills`
    overlap with the job's mandatory or secondary skills. If fewer than `job.panel_size`
    interviewers overlap directly, `all_candidate_ids` appends remaining interviewers
    as a fallback pool so scheduling can still form a full panel.
    """
    job_skills = set(normalize_skills(list(job.mandatory_skills or []) + list(job.secondary_skills or [])))
    interviewers = list(db.scalars(select(Interviewer).order_by(Interviewer.name.asc())))

    scored: list[tuple[int, Interviewer]] = []
    for iv in interviewers:
        iv_skills = set(normalize_skills(iv.expertise_skills or []))
        overlap = len(iv_skills & job_skills)
        scored.append((overlap, iv))

    # Highest overlap first, then deterministic alphabetical order
    scored.sort(key=lambda pair: (-pair[0], pair[1].name.lower()))
    primary_ids = [iv.id for overlap, iv in scored if overlap > 0]
    fallback_ids = [iv.id for overlap, iv in scored if overlap == 0]

    if len(primary_ids) >= job.panel_size:
        return primary_ids, primary_ids + fallback_ids
    return primary_ids, primary_ids + fallback_ids


def find_common_available_slots(
    db: Session,
    *,
    panel_size: int,
    primary_interviewer_ids: list[uuid.UUID],
    all_interviewer_ids: list[uuid.UUID],
    from_date: date | None = None,
) -> list[CommonSlotCandidate]:
    """Find (slot_date, start_time, end_time) windows where >= panel_size interviewers are AVAILABLE."""
    if not all_interviewer_ids or panel_size <= 0:
        return []

    cutoff = from_date or date.today()
    primary_set = set(primary_interviewer_ids)

    rows = db.execute(
        select(
            InterviewerSlot.slot_date,
            InterviewerSlot.start_time,
            InterviewerSlot.end_time,
            InterviewerSlot.interviewer_id,
        )
        .where(
            InterviewerSlot.status == SlotStatus.AVAILABLE,
            InterviewerSlot.slot_date >= cutoff,
            InterviewerSlot.interviewer_id.in_(all_interviewer_ids),
        )
        .order_by(InterviewerSlot.slot_date.asc(), InterviewerSlot.start_time.asc())
    ).all()

    grouped: dict[tuple[date, time, time], set[uuid.UUID]] = {}
    for s_date, s_start, s_end, iv_id in rows:
        grouped.setdefault((s_date, s_start, s_end), set()).add(iv_id)

    candidates: list[CommonSlotCandidate] = []
    for (s_date, s_start, s_end), iv_ids in grouped.items():
        if len(iv_ids) >= panel_size:
            primary_count = len(iv_ids & primary_set)
            candidates.append(
                CommonSlotCandidate(
                    slot_date=s_date,
                    start_time=s_start,
                    end_time=s_end,
                    available_count=len(iv_ids),
                    primary_match_count=primary_count,
                )
            )

    # Prefer slots where a full skill-matched panel is available first, then earliest date/time
    candidates.sort(
        key=lambda c: (
            0 if c.primary_match_count >= panel_size else 1,
            c.slot_date,
            c.start_time,
            -c.primary_match_count,
        )
    )
    return candidates


def _call_structured_llm(prompt: str, schema_cls: type[BaseModel]):
    """Invoke configured Gemini or OpenAI LLM with strict structured output; returns None if unavailable."""
    provider = settings.llm_provider.lower()
    if not settings.llm_api_key or provider not in ("gemini", "openai"):
        return None
    try:
        if provider == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=settings.llm_api_key)
            resp = client.models.generate_content(
                model=settings.llm_model or "gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.0,
                ),
            )
            return schema_cls.model_validate_json(resp.text)

        from openai import OpenAI

        client = OpenAI(api_key=settings.llm_api_key)
        resp = client.beta.chat.completions.parse(
            model=settings.llm_model or "gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format=schema_cls,
            temperature=0.0,
        )
        return resp.choices[0].message.parsed
    except Exception as exc:
        logger.warning("LLM scheduling call failed, falling back to deterministic selection: %s", exc)
        return None


def build_slot_options_context(
    db: Session,
    *,
    all_interviewer_ids: list[uuid.UUID],
    candidate_slots: list[CommonSlotCandidate],
    max_options: int = 8,
) -> list[dict]:
    """Build verified slot options with available interviewer skills and current booked load."""
    if not candidate_slots or not hasattr(db, "execute"):
        return []

    iv_rows = list(db.scalars(select(Interviewer).where(Interviewer.id.in_(all_interviewer_ids))))
    iv_by_id = {iv.id: iv for iv in iv_rows}

    booked_counts: dict[uuid.UUID, int] = {}
    for iv_id in all_interviewer_ids:
        booked_counts[iv_id] = 0
    for s_iv_id in db.scalars(
        select(InterviewerSlot.interviewer_id).where(
            InterviewerSlot.interviewer_id.in_(all_interviewer_ids),
            InterviewerSlot.status == SlotStatus.BOOKED,
        )
    ):
        booked_counts[s_iv_id] = booked_counts.get(s_iv_id, 0) + 1

    options: list[dict] = []
    for idx, win in enumerate(candidate_slots[:max_options]):
        free_iv_ids = list(
            db.scalars(
                select(InterviewerSlot.interviewer_id).where(
                    InterviewerSlot.slot_date == win.slot_date,
                    InterviewerSlot.start_time == win.start_time,
                    InterviewerSlot.end_time == win.end_time,
                    InterviewerSlot.status == SlotStatus.AVAILABLE,
                    InterviewerSlot.interviewer_id.in_(all_interviewer_ids),
                )
            )
        )
        panel_choices = [
            {
                "interviewer_id": str(iv_id),
                "emp_id": iv_by_id[iv_id].external_emp_id,
                "name": iv_by_id[iv_id].name,
                "expertise_skills": list(iv_by_id[iv_id].expertise_skills or []),
                "booked_load": booked_counts.get(iv_id, 0),
            }
            for iv_id in free_iv_ids
            if iv_id in iv_by_id
        ]
        options.append(
            {
                "option_index": idx,
                "date": win.slot_date.isoformat(),
                "start_time": win.start_time.strftime("%H:%M"),
                "end_time": win.end_time.strftime("%H:%M"),
                "available_interviewers": panel_choices,
            }
        )
    return options


def llm_choose_schedule_plan(
    db: Session,
    *,
    job: Job,
    candidate: Candidate,
    primary_interviewer_ids: list[uuid.UUID],
    all_interviewer_ids: list[uuid.UUID],
    candidate_slots: list[CommonSlotCandidate],
) -> tuple[list[CommonSlotCandidate], list[uuid.UUID], str]:
    """Use the LLM agent to select the optimal slot & panel from verified options."""
    if not candidate_slots:
        return candidate_slots, [], "No common slots available."

    options = build_slot_options_context(
        db,
        all_interviewer_ids=all_interviewer_ids,
        candidate_slots=candidate_slots,
    )
    if not options:
        first = candidate_slots[0]
        return (
            candidate_slots,
            [],
            f"Selected earliest available panel window {first.slot_date.isoformat()} {first.start_time.strftime('%H:%M')}-{first.end_time.strftime('%H:%M')}.",
        )

    prompt = (
        "You are an Autonomous Interview Scheduling AI Agent.\n"
        "Pick the best common slot option (`selected_option_index`) and `panel_size` interviewers "
        "(`preferred_interviewer_emp_ids`) from the VERIFIED options below.\n"
        "Criteria:\n"
        "1. Align interviewer `expertise_skills` with the candidate's core skills and job requirements.\n"
        "2. Balance workload by preferring interviewers with lower `booked_load`.\n"
        "3. Prefer earlier dates/times when quality is similar.\n"
        "Only select an `option_index` and `emp_id` values present in that option.\n\n"
        f"Job: {job.title} | Panel Size: {job.panel_size} | Mandatory Skills: {list(job.mandatory_skills or [])}\n"
        f"Candidate: {candidate.full_name} | Experience: {float(candidate.experience_years or 0.0)} yrs | "
        f"Skills: {list(candidate.normalized_skills or [])}\n"
        f"Verified Options:\n{json.dumps(options, indent=2)}"
    )

    decision = _call_structured_llm(prompt, _LLMScheduleDecision)
    if decision is None:
        first = options[0]
        chosen_ivs = sorted(first["available_interviewers"], key=lambda x: x["booked_load"])[: job.panel_size]
        preferred_ids = [uuid.UUID(x["interviewer_id"]) for x in chosen_ivs]
        names = ", ".join(x["name"] for x in chosen_ivs)
        reason = (
            f"Scheduled earliest matching slot {first['date']} {first['start_time']}-{first['end_time']} "
            f"with lowest-load qualified panel ({names})."
        )
        return candidate_slots, preferred_ids, reason

    chosen_idx = decision.selected_option_index
    if not (0 <= chosen_idx < len(candidate_slots)):
        chosen_idx = 0

    reordered = [candidate_slots[chosen_idx]] + [s for i, s in enumerate(candidate_slots) if i != chosen_idx]
    opt = options[chosen_idx] if chosen_idx < len(options) else options[0]
    emp_to_uuid = {iv["emp_id"].upper(): uuid.UUID(iv["interviewer_id"]) for iv in opt["available_interviewers"]}
    preferred_ids = [
        emp_to_uuid[eid.strip().upper()]
        for eid in decision.preferred_interviewer_emp_ids
        if eid.strip().upper() in emp_to_uuid
    ]
    return reordered, preferred_ids, f"AI Scheduler Agent: {decision.reasoning}"


def llm_generate_waitlist_reason(
    db: Session,
    *,
    job: Job,
    candidate: Candidate,
    qualified_count: int,
) -> str:
    """Use the LLM agent (with deterministic fallback) to explain why a candidate was waitlisted."""
    if qualified_count < job.panel_size:
        default_msg = (
            f"No common panel slot available: job requires panel_size={job.panel_size}, "
            f"but only {qualified_count} interviewer(s) are registered in the sheet."
        )
    else:
        default_msg = (
            f"No common AVAILABLE slot found across {job.panel_size} interviewers for {job.title}. "
            "Ask HR to add overlapping availability rows in Google Sheets."
        )

    prompt = (
        "You are an Autonomous Interview Scheduling AI Agent. "
        "Explain concisely in 1-2 sentences why this candidate had to be waitlisted and what HR should update in the Google Sheet.\n"
        f"Job: {job.title} (panel_size={job.panel_size}, mandatory_skills={list(job.mandatory_skills or [])})\n"
        f"Candidate: {candidate.full_name}\n"
        f"Total interviewers available in pool: {qualified_count}\n"
        f"Base diagnostic: {default_msg}"
    )
    advice = _call_structured_llm(prompt, _LLMWaitlistAdvice)
    return f"AI Scheduler Agent: {advice.reason}" if advice else default_msg


def try_atomic_book_slot(
    db: Session,
    *,
    application_id: uuid.UUID,
    primary_interviewer_ids: list[uuid.UUID],
    all_interviewer_ids: list[uuid.UUID],
    candidate_slots: list[CommonSlotCandidate],
    preferred_interviewer_ids: list[uuid.UUID] | None = None,
    agent_notes: str | None = None,
    meeting_base_url: str | None = None,
) -> tuple[Interview | None, str | None]:
    """Attempt to lock `panel_size` AVAILABLE slots atomically (`FOR UPDATE SKIP LOCKED`).

    Returns `(interview, sheet_path)` on success or `(None, None)` if no slot could be locked.
    Idempotent: if an Interview already exists for `application_id`, returns it directly.
    """
    existing = db.scalar(select(Interview).where(Interview.application_id == application_id))
    if existing is not None:
        sheet_path = str(export_latest_sheet(db))
        return existing, sheet_path

    app = db.get(Application, application_id)
    if not app:
        raise ValueError(f"Application {application_id} not found")
    job = db.get(Job, app.job_id)
    cand = db.get(Candidate, app.candidate_id)
    if not job or not cand:
        raise ValueError(f"Job or Candidate missing for application {application_id}")

    panel_size = job.panel_size
    base = (meeting_base_url or "https://meet.jit.si").rstrip("/")

    for window in candidate_slots:
        # Prefer LLM-chosen panel first, then primary skill-matched interviewers, then full pool
        search_pools = []
        if preferred_interviewer_ids and len(preferred_interviewer_ids) >= panel_size:
            search_pools.append(preferred_interviewer_ids)
        if len(primary_interviewer_ids) >= panel_size:
            search_pools.append(primary_interviewer_ids)
        if all_interviewer_ids not in search_pools:
            search_pools.append(all_interviewer_ids)

        locked_slots: list[InterviewerSlot] = []
        for pool in search_pools:
            stmt = (
                select(InterviewerSlot)
                .where(
                    InterviewerSlot.slot_date == window.slot_date,
                    InterviewerSlot.start_time == window.start_time,
                    InterviewerSlot.end_time == window.end_time,
                    InterviewerSlot.status == SlotStatus.AVAILABLE,
                    InterviewerSlot.interviewer_id.in_(pool),
                )
                .order_by(InterviewerSlot.id.asc())
                .limit(panel_size)
                .with_for_update(skip_locked=True)
            )
            found = list(db.scalars(stmt))
            if len(found) == panel_size:
                locked_slots = found
                break

        if len(locked_slots) != panel_size:
            continue

        for slot in locked_slots:
            slot.status = SlotStatus.BOOKED

        meeting_link = f"{base}/recruiter-{uuid.uuid4().hex[:10]}"
        interview = Interview(
            application_id=app.id,
            job_id=job.id,
            candidate_id=cand.id,
            interviewer_ids=[s.interviewer_id for s in locked_slots],
            slot_ids=[s.id for s in locked_slots],
            scheduled_date=window.slot_date,
            start_time=window.start_time,
            end_time=window.end_time,
            meeting_link=meeting_link,
            agent_notes=agent_notes,
            notification_status=NotificationStatus.PENDING,
        )
        db.add(interview)
        app.stage = ApplicationStage.SCHEDULED
        db.flush()

        sheet_path = str(export_latest_sheet(db))
        return interview, sheet_path

    return None, None


def mark_application_waitlisted(db: Session, application_id: uuid.UUID, reason: str | None = None) -> None:
    app = db.get(Application, application_id)
    if not app:
        raise ValueError(f"Application {application_id} not found")
    app.stage = ApplicationStage.WAITLISTED
    if reason:
        base_reason = app.gatekeeper_reason or ""
        if reason not in base_reason:
            app.gatekeeper_reason = f"{base_reason}; {reason}".strip("; ")
    db.flush()


def update_slot_status(db: Session, slot_id: uuid.UUID, new_status: str) -> tuple[InterviewerSlot, str]:
    """Allow HR to toggle an unbooked slot between AVAILABLE and BLOCKED, then sync sheets."""
    slot = db.get(InterviewerSlot, slot_id)
    if not slot:
        raise ValueError("Slot not found")
    if slot.status == SlotStatus.BOOKED:
        raise ValueError("Cannot block a slot that is currently BOOKED for an interview; reschedule or cancel first.")
    if new_status not in (SlotStatus.AVAILABLE, SlotStatus.BLOCKED):
        raise ValueError("Status must be AVAILABLE or BLOCKED")

    slot.status = new_status
    db.flush()
    sheet_path = str(export_latest_sheet(db))
    return slot, sheet_path


def reschedule_interview(
    db: Session,
    *,
    interview_id: uuid.UUID,
    new_date: date,
    new_start_time: time,
    new_end_time: time,
    meeting_link: str | None = None,
) -> tuple[Interview, str]:
    """Allow HR to reschedule an existing interview and sync availability & Google Sheet."""
    if new_end_time <= new_start_time:
        raise ValueError("End time must be after start time")

    iv = db.get(Interview, interview_id)
    if not iv:
        raise ValueError("Interview not found")

    old_slot_ids = set(iv.slot_ids or [])
    for old_sid in old_slot_ids:
        old_slot = db.get(InterviewerSlot, old_sid)
        if old_slot:
            old_slot.status = SlotStatus.AVAILABLE

    new_slot_ids: list[uuid.UUID] = []
    batch_id = uuid.uuid4()
    for iv_id in iv.interviewer_ids or []:
        target = db.scalar(
            select(InterviewerSlot)
            .where(
                InterviewerSlot.interviewer_id == iv_id,
                InterviewerSlot.slot_date == new_date,
                InterviewerSlot.start_time == new_start_time,
                InterviewerSlot.end_time == new_end_time,
            )
            .with_for_update()
        )
        if target is None:
            target = InterviewerSlot(
                interviewer_id=iv_id,
                slot_date=new_date,
                start_time=new_start_time,
                end_time=new_end_time,
                status=SlotStatus.BOOKED,
                sheet_batch_id=batch_id,
            )
            db.add(target)
            db.flush()
        else:
            if target.status == SlotStatus.BOOKED and target.id not in old_slot_ids:
                raise ValueError(f"Interviewer {iv_id} is already booked at {new_date} {new_start_time}")
            target.status = SlotStatus.BOOKED
        new_slot_ids.append(target.id)

    iv.scheduled_date = new_date
    iv.start_time = new_start_time
    iv.end_time = new_end_time
    iv.slot_ids = new_slot_ids
    if meeting_link is not None:
        iv.meeting_link = meeting_link
    db.flush()

    sheet_path = str(export_latest_sheet(db))
    return iv, sheet_path


def cancel_interview(db: Session, interview_id: uuid.UUID) -> str:
    """Allow HR to cancel an interview, freeing slots back to AVAILABLE and syncing sheets."""
    iv = db.get(Interview, interview_id)
    if not iv:
        raise ValueError("Interview not found")

    for sid in iv.slot_ids or []:
        slot = db.get(InterviewerSlot, sid)
        if slot:
            slot.status = SlotStatus.AVAILABLE

    app = db.get(Application, iv.application_id)
    if app:
        app.stage = ApplicationStage.SHORTLISTED

    db.delete(iv)
    db.flush()
    return str(export_latest_sheet(db))

