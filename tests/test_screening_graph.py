"""ScreeningGraph routing tests (Module 1 nodes) with persistence stubbed out."""

import uuid
from contextlib import contextmanager

import pytest

from backend.agents.parser_agent import ParseError, ParseResult
from backend.graphs import screening_graph as sg
from backend.schemas.canonical import CanonicalProfile, WorkExperienceItem
from backend.services import skill_normalizer
from backend.services.skill_taxonomy import iter_alias_rows

RESUME_TEXT = "Jane Doe, Backend Engineer. Python, Postgres. 2020-01 to 2021-12."


@pytest.fixture(autouse=True)
def _stub_io(monkeypatch):
    skill_normalizer.set_alias_map(dict(iter_alias_rows()))
    calls = {"candidate": [], "application": []}

    @contextmanager
    def fake_scope():
        yield None

    def fake_cand(db, **kw):
        calls["candidate"].append(kw)
        return uuid.uuid4()

    def fake_app(db, **kw):
        calls["application"].append(kw)
        return uuid.uuid4()

    monkeypatch.setattr(sg, "session_scope", fake_scope)
    monkeypatch.setattr(sg, "upsert_candidate", fake_cand)
    monkeypatch.setattr(sg, "upsert_application", fake_app)
    monkeypatch.setattr(sg, "embed_profile", lambda p: [0.0] * 768)
    sg._compiled = None
    yield calls
    sg._compiled = None
    skill_normalizer.invalidate_cache()


def _initial():
    return {
        "job_id": str(uuid.uuid4()),
        "full_name": "Jane Doe",
        "email": "jane@example.com",
        "resume_filename": "cv.txt",
        "resume_file_path": "mem://cv.txt",
        "raw_resume_text": RESUME_TEXT,
    }


def _ok_result():
    profile = CanonicalProfile(
        entity_type="resume",
        title_or_role="Backend Engineer",
        core_skills=["Python", "Postgres", "python"],
        experience_details=[WorkExperienceItem(role="Backend Engineer", start_date="2020-01", end_date="2021-12")],
        total_experience_years=99,  # LLM's number must be ignored
    )
    return ParseResult(profile=profile, stated_min_experience_years=None, provider="test")


def test_happy_path_normalizes_and_persists(monkeypatch, _stub_io):
    monkeypatch.setattr(sg, "parse_document", lambda *a, **k: _ok_result())
    final = sg.run_screening(_initial())
    assert final["stage"] == "PARSED"
    assert final["normalized_skills"] == ["python", "postgresql"]
    assert final["experience_years"] == 2.0
    assert final["structured_json"]["total_experience_years"] == 2.0
    assert _stub_io["application"][0]["stage"] == "PARSED"


def test_retry_once_with_feedback_then_succeed(monkeypatch):
    seen_feedback = []

    def flaky(text, entity_type, title_hint=None, feedback=None):
        seen_feedback.append(feedback)
        if len(seen_feedback) == 1:
            raise ParseError("bad json")
        return _ok_result()

    monkeypatch.setattr(sg, "parse_document", flaky)
    final = sg.run_screening(_initial())
    assert final["stage"] == "PARSED"
    assert seen_feedback == [None, "bad json"]
    assert final["parse_retries"] == 2


def test_parse_failed_after_max_attempts(monkeypatch, _stub_io):
    attempts = []

    def always_fail(*a, **k):
        attempts.append(1)
        raise ParseError("nope")

    monkeypatch.setattr(sg, "parse_document", always_fail)
    final = sg.run_screening(_initial())
    assert len(attempts) == sg.MAX_PARSE_ATTEMPTS
    assert final["stage"] == "PARSE_FAILED"
    assert _stub_io["application"][0]["stage"] == "PARSE_FAILED"
    assert _stub_io["candidate"][0]["structured_json"]["parse_status"] == "PARSE_FAILED"


def test_extraction_failure_routes_to_parse_failed(monkeypatch, _stub_io):
    def boom(uri):
        raise OSError("missing file")

    monkeypatch.setattr(sg.storage, "load_resume", boom)
    init = _initial()
    del init["raw_resume_text"]
    final = sg.run_screening(init)
    assert final["stage"] == "PARSE_FAILED"
    assert any("EXTRACTION_FAILED" in e for e in final["errors"])
