"""LangGraph Graph 2: SchedulingGraph.

Workflow triggered when the recruiter shortlists candidates:

    find_qualified_panel -> query_common_slots -(slot found?)-> atomic_book_and_sync_sheet -> [send_notifications] -> END
                                                   |
                                                   +-(no slot)-> mark_waitlisted -> END

Module 3 attaches its `send_notifications_node` via `build_scheduling_graph(downstream=...)`
and optional PostgresSaver checkpointer.
"""

import logging
import threading
import uuid
from collections.abc import Callable
from datetime import date, time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from backend.agents.scheduler_agent import (
    CommonSlotCandidate,
    find_common_available_slots,
    find_qualified_interviewers,
    llm_choose_schedule_plan,
    llm_generate_waitlist_reason,
    mark_application_waitlisted,
    try_atomic_book_slot,
)
from backend.db.models import (
    Application,
    ApplicationStage,
    Candidate,
    GatekeeperStatus,
    Interviewer,
    InterviewerSlot,
    Job,
    JobStatus,
    SlotStatus,
)
from backend.db.session import session_scope
from backend.services.google_sheet_sync import pull_from_active_google_sheet

logger = logging.getLogger(__name__)


class SchedulingState(TypedDict, total=False):
    job_id: str
    application_id: str
    candidate_id: str
    candidate_name: str
    job_title: str
    panel_size: int
    mandatory_skills: list[str]
    primary_interviewer_ids: list[str]
    qualified_interviewer_ids: list[str]
    preferred_interviewer_ids: list[str]
    candidate_slots: list[dict]
    selected_slot: dict | None
    interview_id: str | None
    interviewer_ids: list[str]
    interviewer_names: list[str]
    interviewer_emails: list[str]
    meeting_link: str | None
    agent_notes: str | None
    sheet_path: str | None
    meeting_base_url: str | None
    from_date: str | None
    skip_google_sheet_sync: bool
    google_sheet_synced: bool
    status: str  # SHORTLISTED | SCHEDULED | WAITLISTED | NOTIFIED
    reason: str | None
    error: str | None


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def sync_google_sheet_node(state: SchedulingState) -> dict[str, Any]:
    """Pull HR's latest edits from the active Google Sheet (if connected) before slot lookup."""
    if state.get("skip_google_sheet_sync"):
        return {"google_sheet_synced": True}
    try:
        with session_scope() as db:
            res = pull_from_active_google_sheet(db)
        return {"google_sheet_synced": res is not None}
    except Exception as exc:
        logger.warning("Pre-scheduling Google Sheet sync failed (continuing with DB slots): %s", exc)
        return {"google_sheet_synced": False}


def find_qualified_panel_node(state: SchedulingState) -> dict[str, Any]:
    app_id = uuid.UUID(state["application_id"])
    with session_scope() as db:
        app = db.get(Application, app_id)
        if not app:
            return {"status": ApplicationStage.WAITLISTED, "error": f"Application {app_id} not found"}
        job = db.get(Job, app.job_id)
        cand = db.get(Candidate, app.candidate_id)
        if not job or not cand:
            return {"status": ApplicationStage.WAITLISTED, "error": "Job or candidate missing"}

        primary_ids, all_ids = find_qualified_interviewers(db, job)
        return {
            "job_id": str(job.id),
            "candidate_id": str(cand.id),
            "candidate_name": cand.full_name,
            "job_title": job.title,
            "panel_size": job.panel_size,
            "mandatory_skills": list(job.mandatory_skills or []),
            "primary_interviewer_ids": [str(i) for i in primary_ids],
            "qualified_interviewer_ids": [str(i) for i in all_ids],
        }


def query_common_slots_node(state: SchedulingState) -> dict[str, Any]:
    if state.get("error"):
        return {"candidate_slots": []}

    panel_size = int(state.get("panel_size", 2))
    primary_ids = [uuid.UUID(i) for i in state.get("primary_interviewer_ids", [])]
    all_ids = [uuid.UUID(i) for i in state.get("qualified_interviewer_ids", [])]
    from_dt = date.fromisoformat(state["from_date"]) if state.get("from_date") else None

    with session_scope() as db:
        slots = find_common_available_slots(
            db,
            panel_size=panel_size,
            primary_interviewer_ids=primary_ids,
            all_interviewer_ids=all_ids,
            from_date=from_dt,
        )
    return {
        "candidate_slots": [
            {
                "slot_date": s.slot_date.isoformat(),
                "start_time": s.start_time.strftime("%H:%M:%S"),
                "end_time": s.end_time.strftime("%H:%M:%S"),
                "available_count": s.available_count,
                "primary_match_count": s.primary_match_count,
            }
            for s in slots
        ]
    }


def llm_scheduling_agent_node(state: SchedulingState) -> dict[str, Any]:
    """LLM Scheduling Agent selects the optimal slot & balanced panel from verified options."""
    app_id = uuid.UUID(state["application_id"])
    primary_ids = [uuid.UUID(i) for i in state.get("primary_interviewer_ids", [])]
    all_ids = [uuid.UUID(i) for i in state.get("qualified_interviewer_ids", [])]
    windows = [
        CommonSlotCandidate(
            slot_date=date.fromisoformat(item["slot_date"]),
            start_time=time.fromisoformat(item["start_time"]),
            end_time=time.fromisoformat(item["end_time"]),
            available_count=int(item["available_count"]),
            primary_match_count=int(item["primary_match_count"]),
        )
        for item in state.get("candidate_slots", [])
    ]

    with session_scope() as db:
        app = db.get(Application, app_id)
        job = db.get(Job, app.job_id) if app else None
        cand = db.get(Candidate, app.candidate_id) if app else None
        if not job or not cand:
            return {"preferred_interviewer_ids": [], "agent_notes": "Selected earliest available slot."}

        ordered_slots, preferred_ids, reasoning = llm_choose_schedule_plan(
            db,
            job=job,
            candidate=cand,
            primary_interviewer_ids=primary_ids,
            all_interviewer_ids=all_ids,
            candidate_slots=windows,
        )

    return {
        "candidate_slots": [
            {
                "slot_date": s.slot_date.isoformat(),
                "start_time": s.start_time.strftime("%H:%M:%S"),
                "end_time": s.end_time.strftime("%H:%M:%S"),
                "available_count": s.available_count,
                "primary_match_count": s.primary_match_count,
            }
            for s in ordered_slots
        ],
        "preferred_interviewer_ids": [str(i) for i in preferred_ids],
        "agent_notes": reasoning,
        "reason": reasoning,
    }


def llm_waitlist_advisor_node(state: SchedulingState) -> dict[str, Any]:
    """Generate an LLM-backed HR waitlist explanation when no common slots match."""
    app_id = uuid.UUID(state["application_id"])
    qualified_count = len(state.get("qualified_interviewer_ids", []))
    with session_scope() as db:
        app = db.get(Application, app_id)
        job = db.get(Job, app.job_id) if app else None
        cand = db.get(Candidate, app.candidate_id) if app else None
        if job and cand:
            reason = llm_generate_waitlist_reason(
                db, job=job, candidate=cand, qualified_count=qualified_count
            )
            return {"reason": reason, "agent_notes": reason}
    return {"reason": "No common panel slot available"}


def atomic_book_and_sync_sheet_node(state: SchedulingState) -> dict[str, Any]:
    app_id = uuid.UUID(state["application_id"])
    primary_ids = [uuid.UUID(i) for i in state.get("primary_interviewer_ids", [])]
    all_ids = [uuid.UUID(i) for i in state.get("qualified_interviewer_ids", [])]
    preferred_ids = [uuid.UUID(i) for i in state.get("preferred_interviewer_ids", [])]
    windows = [
        CommonSlotCandidate(
            slot_date=date.fromisoformat(item["slot_date"]),
            start_time=time.fromisoformat(item["start_time"]),
            end_time=time.fromisoformat(item["end_time"]),
            available_count=int(item["available_count"]),
            primary_match_count=int(item["primary_match_count"]),
        )
        for item in state.get("candidate_slots", [])
    ]

    with session_scope() as db:
        interview, sheet_path = try_atomic_book_slot(
            db,
            application_id=app_id,
            primary_interviewer_ids=primary_ids,
            all_interviewer_ids=all_ids,
            candidate_slots=windows,
            preferred_interviewer_ids=preferred_ids or None,
            agent_notes=state.get("agent_notes"),
            meeting_base_url=state.get("meeting_base_url"),
        )
        if interview is None:
            return {
                "interview_id": None,
                "selected_slot": None,
                "status": ApplicationStage.WAITLISTED,
                "reason": "No common panel slot available",
            }

        panel = list(
            db.scalars(select(Interviewer).where(Interviewer.id.in_(interview.interviewer_ids)))
        )
        panel_by_id = {iv.id: iv for iv in panel}
        ordered_panel = [panel_by_id[iv_id] for iv_id in interview.interviewer_ids if iv_id in panel_by_id]

        return {
            "interview_id": str(interview.id),
            "interviewer_ids": [str(iv.id) for iv in ordered_panel],
            "interviewer_names": [iv.name for iv in ordered_panel],
            "interviewer_emails": [iv.email for iv in ordered_panel],
            "selected_slot": {
                "slot_date": interview.scheduled_date.isoformat(),
                "start_time": interview.start_time.strftime("%H:%M"),
                "end_time": interview.end_time.strftime("%H:%M"),
            },
            "meeting_link": interview.meeting_link,
            "agent_notes": getattr(interview, "agent_notes", None) or state.get("agent_notes"),
            "sheet_path": sheet_path,
            "status": ApplicationStage.SCHEDULED,
            "reason": state.get("agent_notes") or "Interview scheduled and Google Sheet updated",
        }


def mark_waitlisted_node(state: SchedulingState) -> dict[str, Any]:
    app_id = uuid.UUID(state["application_id"])
    reason = state.get("reason") or state.get("error") or "No common panel slot available"
    with session_scope() as db:
        mark_application_waitlisted(db, app_id, reason=reason)
    return {
        "status": ApplicationStage.WAITLISTED,
        "reason": reason,
        "interview_id": None,
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def route_after_slot_search(state: SchedulingState) -> str:
    if state.get("candidate_slots"):
        return "llm_scheduling_agent"
    return "llm_waitlist_advisor"


def route_after_booking(state: SchedulingState) -> str:
    if state.get("interview_id"):
        return "booked"
    return "llm_waitlist_advisor"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_scheduling_graph(downstream: list[tuple[str, Callable]] | None = None) -> StateGraph:
    """Build (uncompiled) SchedulingGraph.

    `downstream`: optional (name, node) pairs appended after `atomic_book_and_sync_sheet`
    (e.g. Module 3: `[("send_notifications", send_notifications_node)]`).
    """
    g = StateGraph(SchedulingState)
    g.add_node("sync_google_sheet", sync_google_sheet_node)
    g.add_node("find_qualified_panel", find_qualified_panel_node)
    g.add_node("query_common_slots", query_common_slots_node)
    g.add_node("llm_scheduling_agent", llm_scheduling_agent_node)
    g.add_node("llm_waitlist_advisor", llm_waitlist_advisor_node)
    g.add_node("atomic_book_and_sync_sheet", atomic_book_and_sync_sheet_node)
    g.add_node("mark_waitlisted", mark_waitlisted_node)

    g.add_edge(START, "sync_google_sheet")
    g.add_edge("sync_google_sheet", "find_qualified_panel")
    g.add_edge("find_qualified_panel", "query_common_slots")
    g.add_conditional_edges(
        "query_common_slots",
        route_after_slot_search,
        {
            "llm_scheduling_agent": "llm_scheduling_agent",
            "llm_waitlist_advisor": "llm_waitlist_advisor",
        },
    )
    g.add_edge("llm_scheduling_agent", "atomic_book_and_sync_sheet")
    g.add_edge("llm_waitlist_advisor", "mark_waitlisted")
    g.add_edge("mark_waitlisted", END)

    if downstream:
        first_name, first_node = downstream[0]
        g.add_node(first_name, first_node)
        g.add_conditional_edges(
            "atomic_book_and_sync_sheet",
            route_after_booking,
            {
                "booked": first_name,
                "llm_waitlist_advisor": "llm_waitlist_advisor",
            },
        )
        prev = first_name
        for name, node in downstream[1:]:
            g.add_node(name, node)
            g.add_edge(prev, name)
            prev = name
        g.add_edge(prev, END)
    else:
        g.add_conditional_edges(
            "atomic_book_and_sync_sheet",
            route_after_booking,
            {
                "booked": END,
                "llm_waitlist_advisor": "llm_waitlist_advisor",
            },
        )

    return g


_compiled = None
_graph_lock = threading.Lock()


def get_scheduling_graph():
    global _compiled
    if _compiled is None:
        with _graph_lock:
            if _compiled is None:
                _compiled = build_scheduling_graph().compile()
    return _compiled


def run_scheduling(initial: SchedulingState) -> SchedulingState:
    state: SchedulingState = {"status": ApplicationStage.SHORTLISTED, **initial}
    return get_scheduling_graph().invoke(state)


def auto_schedule_qualified_applications(
    db,
    *,
    job_id: uuid.UUID | None = None,
    skip_initial_sheet_sync: bool = False,
) -> list[dict[str, Any]]:
    """Automatically run the LLM Scheduling Agent for unscheduled PASS applications.

    Ordered by `final_score DESC` so highest-ranked candidates get priority on slots.
    """
    from backend.services.google_sheet_sync import get_active_google_sheet_config

    has_slots = db.scalar(
        select(InterviewerSlot.id).where(InterviewerSlot.status == SlotStatus.AVAILABLE).limit(1)
    )
    has_gsheet = get_active_google_sheet_config(db) is not None
    if not has_slots and (skip_initial_sheet_sync or not has_gsheet):
        return []

    stmt = (
        select(Application, Candidate)
        .join(Candidate, Candidate.id == Application.candidate_id)
        .join(Job, Job.id == Application.job_id)
        .where(
            Application.gatekeeper_status == GatekeeperStatus.PASS,
            Application.stage.in_(
                [ApplicationStage.SCREENED, ApplicationStage.SHORTLISTED, ApplicationStage.WAITLISTED]
            ),
            Job.status == JobStatus.PUBLISHED,
        )
        .order_by(Application.final_score.desc(), Application.created_at.asc())
    )
    if job_id is not None:
        stmt = stmt.where(Application.job_id == job_id)

    rows = db.execute(stmt).all()
    if not rows:
        return []

    for app, _ in rows:
        app.stage = ApplicationStage.SHORTLISTED
    db.commit()

    results: list[dict[str, Any]] = []
    for idx, (app, cand) in enumerate(rows):
        final_state = run_scheduling(
            {
                "job_id": str(app.job_id),
                "application_id": str(app.id),
                "candidate_id": str(cand.id),
                "skip_google_sheet_sync": skip_initial_sheet_sync or idx > 0,
            }
        )
        results.append(
            {
                "application_id": str(app.id),
                "candidate_id": str(cand.id),
                "candidate_name": cand.full_name,
                "job_id": str(app.job_id),
                **final_state,
            }
        )
    return results

