"""Module 2 Auto-Scheduler, SchedulingGraph, and full ScreeningGraph routing tests."""

from contextlib import contextmanager
from datetime import date, time
from types import SimpleNamespace
import threading
import uuid

import pytest

from backend.agents import parser_agent, scheduler_agent
from backend.db.models import ApplicationStage, GatekeeperStatus, SlotStatus
from backend.graphs import scheduling_graph as sch_g
from backend.graphs import screening_graph as scr_g
from backend.schemas.canonical import CanonicalProfile, WorkExperienceItem
from backend.services import skill_normalizer
from backend.services.screener import GatekeeperResult
from backend.services.matcher import KeywordBreakdown, MatchScoreResult
from backend.services.skill_taxonomy import iter_alias_rows


@pytest.fixture(autouse=True)
def _reset_graphs():
    skill_normalizer.set_alias_map(dict(iter_alias_rows()))
    scr_g._compiled = None
    scr_g._compiled_full = None
    sch_g._compiled = None
    yield
    scr_g._compiled = None
    scr_g._compiled_full = None
    sch_g._compiled = None
    skill_normalizer.invalidate_cache()


# ---------------------------------------------------------------------------
# Full ScreeningGraph (Module 1 + Module 2 conditional routing)
# ---------------------------------------------------------------------------
def test_full_screening_graph_pass_routes_to_hybrid_matcher(monkeypatch):
    @contextmanager
    def fake_scope():
        yield None

    profile = CanonicalProfile(
        entity_type="resume",
        title_or_role="Backend Engineer",
        core_skills=["Python", "Postgres"],
        experience_details=[WorkExperienceItem(role="SWE", start_date="2020-01", end_date="2023-12")],
    )
    monkeypatch.setattr(scr_g, "session_scope", fake_scope)
    monkeypatch.setattr(
        scr_g,
        "parse_document",
        lambda *a, **k: parser_agent.ParseResult(profile=profile, stated_min_experience_years=None, provider="test"),
    )
    monkeypatch.setattr(scr_g, "embed_profile", lambda p: [0.1] * 768)
    monkeypatch.setattr(scr_g, "upsert_candidate", lambda *a, **k: uuid.uuid4())
    monkeypatch.setattr(scr_g, "upsert_application", lambda *a, **k: uuid.uuid4())
    monkeypatch.setattr(
        scr_g,
        "evaluate_application_gatekeeper",
        lambda db, app_id: GatekeeperResult(
            passed=True,
            status=GatekeeperStatus.PASS,
            reason="Passed all hard constraints",
            missing_skills=[],
            candidate_experience=4.0,
            required_experience=3.0,
        ),
    )
    monkeypatch.setattr(
        scr_g,
        "score_application",
        lambda db, app_id, **kw: MatchScoreResult(
            embedding_score=0.85,
            keyword_score=0.75,
            final_score=0.81,
            breakdown=KeywordBreakdown(1.0, 0.5, 0.5, 0.75),
        ),
    )

    final = scr_g.run_full_screening(
        {
            "job_id": str(uuid.uuid4()),
            "full_name": "Aarav",
            "email": "aarav@example.com",
            "resume_filename": "cv.txt",
            "resume_file_path": "mem://cv.txt",
            "raw_resume_text": "Backend Engineer Python Postgres",
        }
    )
    assert final["gatekeeper_status"] == GatekeeperStatus.PASS
    assert final["final_score"] == 0.81
    assert final["stage"] == ApplicationStage.SCREENED


def test_full_screening_graph_reject_skips_hybrid_matcher(monkeypatch):
    @contextmanager
    def fake_scope():
        yield None

    profile = CanonicalProfile(
        entity_type="resume",
        title_or_role="Junior Dev",
        core_skills=["Python"],
        experience_details=[WorkExperienceItem(role="SWE", start_date="2025-01", end_date="2025-12")],
    )
    monkeypatch.setattr(scr_g, "session_scope", fake_scope)
    monkeypatch.setattr(
        scr_g,
        "parse_document",
        lambda *a, **k: parser_agent.ParseResult(profile=profile, stated_min_experience_years=None, provider="test"),
    )
    monkeypatch.setattr(scr_g, "embed_profile", lambda p: [0.1] * 768)
    monkeypatch.setattr(scr_g, "upsert_candidate", lambda *a, **k: uuid.uuid4())
    monkeypatch.setattr(scr_g, "upsert_application", lambda *a, **k: uuid.uuid4())
    monkeypatch.setattr(
        scr_g,
        "evaluate_application_gatekeeper",
        lambda db, app_id: GatekeeperResult(
            passed=False,
            status=GatekeeperStatus.REJECT,
            reason="Experience 1.00 yrs < 3.00 yrs required",
            missing_skills=[],
            candidate_experience=1.0,
            required_experience=3.0,
        ),
    )

    def _must_not_run(*a, **k):
        raise AssertionError("hybrid_matcher must not execute for REJECT candidates")

    monkeypatch.setattr(scr_g, "score_application", _must_not_run)

    final = scr_g.run_full_screening(
        {
            "job_id": str(uuid.uuid4()),
            "full_name": "Meera",
            "email": "meera@example.com",
            "resume_filename": "cv.txt",
            "resume_file_path": "mem://cv.txt",
            "raw_resume_text": "Junior Dev Python",
        }
    )
    assert final["gatekeeper_status"] == GatekeeperStatus.REJECT
    assert final["final_score"] == 0.0
    assert final["stage"] == ApplicationStage.SCREENED


# ---------------------------------------------------------------------------
# SchedulingGraph + Concurrent Atomic Slot Reservation
# ---------------------------------------------------------------------------
def test_scheduling_graph_routes_to_waitlist_when_no_common_slots(monkeypatch):
    app_id = uuid.uuid4()
    job_id = uuid.uuid4()
    cand_id = uuid.uuid4()
    app = SimpleNamespace(id=app_id, job_id=job_id, candidate_id=cand_id, stage=ApplicationStage.SHORTLISTED)
    job = SimpleNamespace(id=job_id, title="Backend Engineer", panel_size=2, mandatory_skills=["python"])
    cand = SimpleNamespace(id=cand_id, full_name="Aarav")

    waitlisted_calls = []

    @contextmanager
    def fake_scope():
        class _DB:
            def get(self, model, key):
                if key == app_id:
                    return app
                if key == job_id:
                    return job
                if key == cand_id:
                    return cand
                return None
        yield _DB()

    monkeypatch.setattr(sch_g, "session_scope", fake_scope)
    monkeypatch.setattr(sch_g, "find_qualified_interviewers", lambda db, j: ([], []))
    monkeypatch.setattr(sch_g, "find_common_available_slots", lambda *a, **k: [])
    monkeypatch.setattr(
        sch_g,
        "mark_application_waitlisted",
        lambda db, aid, reason=None: waitlisted_calls.append((aid, reason)),
    )

    final = sch_g.run_scheduling({"application_id": str(app_id)})
    assert final["status"] == ApplicationStage.WAITLISTED
    assert final["interview_id"] is None
    assert len(waitlisted_calls) == 1


def test_scheduling_graph_concurrent_slot_contention_prevents_double_booking(monkeypatch):
    """Simulate 2 candidates competing concurrently for 1 shared 2-person panel slot."""
    job_id = uuid.uuid4()
    iv1_id, iv2_id = uuid.uuid4(), uuid.uuid4()
    cand1_id, cand2_id = uuid.uuid4(), uuid.uuid4()
    app1_id, app2_id = uuid.uuid4(), uuid.uuid4()

    slot_lock = threading.Lock()
    slots = [
        SimpleNamespace(
            id=uuid.uuid4(),
            interviewer_id=iv1_id,
            slot_date=date(2026, 12, 10),
            start_time=time(10, 0),
            end_time=time(11, 0),
            status=SlotStatus.AVAILABLE,
        ),
        SimpleNamespace(
            id=uuid.uuid4(),
            interviewer_id=iv2_id,
            slot_date=date(2026, 12, 10),
            start_time=time(10, 0),
            end_time=time(11, 0),
            status=SlotStatus.AVAILABLE,
        ),
    ]
    interviewers = {
        iv1_id: SimpleNamespace(id=iv1_id, name="Priya", email="priya@company.com", expertise_skills=["python"]),
        iv2_id: SimpleNamespace(id=iv2_id, name="Rahul", email="rahul@company.com", expertise_skills=["python"]),
    }
    apps = {
        app1_id: SimpleNamespace(id=app1_id, job_id=job_id, candidate_id=cand1_id, stage=ApplicationStage.SHORTLISTED, gatekeeper_reason=None),
        app2_id: SimpleNamespace(id=app2_id, job_id=job_id, candidate_id=cand2_id, stage=ApplicationStage.SHORTLISTED, gatekeeper_reason=None),
    }
    cands = {
        cand1_id: SimpleNamespace(id=cand1_id, full_name="Candidate 1"),
        cand2_id: SimpleNamespace(id=cand2_id, full_name="Candidate 2"),
    }
    job = SimpleNamespace(id=job_id, title="Backend Engineer", panel_size=2, mandatory_skills=["python"])

    @contextmanager
    def fake_scope():
        class _FakeScalars:
            def __init__(self, items):
                self._items = items

            def __iter__(self):
                return iter(self._items)

        class _FakeDB:
            def get(self, model, key):
                return apps.get(key) or cands.get(key) or (job if key == job_id else None)

            def scalars(self, stmt):
                return _FakeScalars(list(interviewers.values()))

            def flush(self):
                pass

        yield _FakeDB()

    def fake_atomic_book(db, *, application_id, **kw):
        with slot_lock:
            free = [s for s in slots if s.status == SlotStatus.AVAILABLE]
            if len(free) < 2:
                return None, None
            for s in free[:2]:
                s.status = SlotStatus.BOOKED
            iv = SimpleNamespace(
                id=uuid.uuid4(),
                interviewer_ids=[s.interviewer_id for s in free[:2]],
                scheduled_date=free[0].slot_date,
                start_time=free[0].start_time,
                end_time=free[0].end_time,
                meeting_link="https://meet.jit.si/recruiter-test",
            )
            apps[application_id].stage = ApplicationStage.SCHEDULED
            return iv, "storage/sheets/interviewer_availability_latest.xlsx"

    monkeypatch.setattr(sch_g, "session_scope", fake_scope)
    monkeypatch.setattr(sch_g, "find_qualified_interviewers", lambda db, j: ([iv1_id, iv2_id], [iv1_id, iv2_id]))
    monkeypatch.setattr(
        sch_g,
        "find_common_available_slots",
        lambda *a, **k: [
            scheduler_agent.CommonSlotCandidate(
                slot_date=date(2026, 12, 10),
                start_time=time(10, 0),
                end_time=time(11, 0),
                available_count=2,
                primary_match_count=2,
            )
        ],
    )
    monkeypatch.setattr(sch_g, "try_atomic_book_slot", fake_atomic_book)

    results = {}
    errors = []

    def _worker(aid):
        try:
            results[aid] = sch_g.run_scheduling({"application_id": str(aid)})
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(app1_id,))
    t2 = threading.Thread(target=_worker, args=(app2_id,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors, f"Worker thread raised: {errors}"
    statuses = [results[app1_id]["status"], results[app2_id]["status"]]
    assert sorted(statuses) == [ApplicationStage.SCHEDULED, ApplicationStage.WAITLISTED]
    assert all(s.status == SlotStatus.BOOKED for s in slots)


def test_llm_choose_schedule_plan_reorders_slots_and_prefers_panel(monkeypatch):
    iv1_id, iv2_id, iv3_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    job = SimpleNamespace(id=uuid.uuid4(), title="Backend Engineer", panel_size=2, mandatory_skills=["python", "docker"])
    cand = SimpleNamespace(id=uuid.uuid4(), full_name="Aarav", experience_years=4.0, normalized_skills=["python", "docker"])

    slots = [
        scheduler_agent.CommonSlotCandidate(date(2026, 12, 8), time(10, 0), time(11, 0), 2, 1),
        scheduler_agent.CommonSlotCandidate(date(2026, 12, 9), time(11, 0), time(12, 0), 2, 2),
    ]
    options = [
        {
            "option_index": 0,
            "date": "2026-12-08",
            "start_time": "10:00",
            "end_time": "11:00",
            "available_interviewers": [
                {"interviewer_id": str(iv1_id), "emp_id": "EMP101", "name": "Priya", "expertise_skills": ["python"], "booked_load": 2},
                {"interviewer_id": str(iv3_id), "emp_id": "EMP103", "name": "Anita", "expertise_skills": ["aws"], "booked_load": 1},
            ],
        },
        {
            "option_index": 1,
            "date": "2026-12-09",
            "start_time": "11:00",
            "end_time": "12:00",
            "available_interviewers": [
                {"interviewer_id": str(iv1_id), "emp_id": "EMP101", "name": "Priya", "expertise_skills": ["python"], "booked_load": 0},
                {"interviewer_id": str(iv2_id), "emp_id": "EMP102", "name": "Rahul", "expertise_skills": ["docker"], "booked_load": 0},
            ],
        },
    ]
    monkeypatch.setattr(scheduler_agent, "build_slot_options_context", lambda *a, **k: options)
    monkeypatch.setattr(
        scheduler_agent,
        "_call_structured_llm",
        lambda prompt, schema: scheduler_agent._LLMScheduleDecision(
            selected_option_index=1,
            preferred_interviewer_emp_ids=["EMP101", "EMP102"],
            reasoning="Both Priya and Rahul match Python+Docker with zero load.",
        ),
    )

    reordered, preferred_ids, reasoning = scheduler_agent.llm_choose_schedule_plan(
        None,
        job=job,
        candidate=cand,
        primary_interviewer_ids=[iv1_id, iv2_id],
        all_interviewer_ids=[iv1_id, iv2_id, iv3_id],
        candidate_slots=slots,
    )
    assert reordered[0].slot_date == date(2026, 12, 9)
    assert preferred_ids == [iv1_id, iv2_id]
    assert "Priya and Rahul" in reasoning


