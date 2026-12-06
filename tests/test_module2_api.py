"""Module 2 FastAPI router, schema, and endpoint logic tests (with mocked DB session)."""

from datetime import datetime, timezone
import io
from types import SimpleNamespace
import uuid

from fastapi import HTTPException, UploadFile
import pytest

from backend.api.v1 import interviewers, screening
from backend.db.models import ApplicationStage, GatekeeperStatus
from backend.main import app
from backend.schemas.module2 import EvaluateJobRequest, ShortlistRequest


def test_module2_routes_are_registered():
    paths = set(app.openapi()["paths"].keys())
    expected = {
        "/api/v1/jobs/{job_id}/evaluate",
        "/api/v1/jobs/{job_id}/candidates",
        "/api/v1/jobs/{job_id}/shortlist",
        "/api/v1/jobs/{job_id}/auto-schedule",
        "/api/v1/jobs/{job_id}/interviews",
        "/api/v1/interviewers/upload-sheet",
        "/api/v1/interviewers/download-sheet",
        "/api/v1/interviewers/slots",
    }
    assert expected <= paths


def test_shortlist_rejects_failed_gatekeeper_candidate():
    job_id = uuid.uuid4()
    app_id = uuid.uuid4()
    cand_id = uuid.uuid4()

    job = SimpleNamespace(id=job_id, title="Backend Engineer")
    cand = SimpleNamespace(id=cand_id, full_name="Meera")
    application = SimpleNamespace(
        id=app_id,
        job_id=job_id,
        candidate_id=cand_id,
        stage=ApplicationStage.SCREENED,
        gatekeeper_status=GatekeeperStatus.REJECT,
    )

    class _FakeExec:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class _FakeDB:
        def get(self, model, key):
            return job if key == job_id else None

        def execute(self, stmt):
            return _FakeExec([(application, cand)])

    with pytest.raises(HTTPException) as exc_info:
        screening.shortlist_and_schedule(
            job_id=job_id,
            payload=ShortlistRequest(application_ids=[app_id]),
            db=_FakeDB(),
        )
    assert exc_info.value.status_code == 409
    assert "failed deterministic screening" in exc_info.value.detail


def test_upload_sheet_rejects_unsupported_extension():
    class _FakeDB:
        pass

    bad_file = UploadFile(filename="panel.pdf", file=io.BytesIO(b"not-a-sheet"))
    with pytest.raises(HTTPException) as exc_info:
        interviewers.upload_availability_sheet(file=bad_file, db=_FakeDB())
    assert exc_info.value.status_code == 415


def test_ranked_candidates_endpoint_returns_default_weights_and_formula():
    job_id = uuid.uuid4()
    job = SimpleNamespace(
        id=job_id,
        title="Backend Engineer",
        min_experience_years=3.0,
        mandatory_skills=["python", "postgresql"],
        secondary_skills=["aws"],
        structured_json={"core_skills": ["python", "postgresql"], "secondary_skills": ["aws"]},
        raw_description="Backend Engineer with Python, PostgreSQL, and AWS",
    )
    cand_pass = SimpleNamespace(
        id=uuid.uuid4(),
        full_name="Aarav",
        email="aarav@example.com",
        location="Bengaluru",
        experience_years=4.5,
        normalized_skills=["python", "postgresql", "aws"],
        structured_json={"title_or_role": "Backend Engineer", "core_skills": ["python", "postgresql"], "secondary_skills": ["aws"]},
    )
    app_pass = SimpleNamespace(
        id=uuid.uuid4(),
        job_id=job_id,
        candidate_id=cand_pass.id,
        gatekeeper_status=GatekeeperStatus.PASS,
        gatekeeper_reason="Passed all hard constraints",
        embedding_score=0.84,
        keyword_score=0.78,
        final_score=0.816,
        stage=ApplicationStage.SCREENED,
        created_at=datetime.now(timezone.utc),
    )
    cand_reject = SimpleNamespace(
        id=uuid.uuid4(),
        full_name="Rohan",
        email="rohan@example.com",
        location="Pune",
        experience_years=1.5,
        normalized_skills=["python"],
        structured_json={"title_or_role": "Junior Dev", "core_skills": ["python"]},
    )
    app_reject = SimpleNamespace(
        id=uuid.uuid4(),
        job_id=job_id,
        candidate_id=cand_reject.id,
        gatekeeper_status=GatekeeperStatus.REJECT,
        gatekeeper_reason="Experience 1.50 yrs < 3.00 yrs required; Missing mandatory skills: postgresql",
        embedding_score=0.0,
        keyword_score=0.0,
        final_score=0.0,
        stage=ApplicationStage.SCREENED,
        created_at=datetime.now(timezone.utc),
    )

    class _FakeExec:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class _FakeDB:
        def get(self, model, key):
            return job if key == job_id else None

        def execute(self, stmt):
            return _FakeExec([(app_pass, cand_pass), (app_reject, cand_reject)])

    res = screening.list_ranked_candidates(job_id=job_id, db=_FakeDB())
    assert res.weight_embedding == 0.60
    assert res.weight_keyword == 0.40
    assert len(res.passed_candidates) == 1
    passed_item = res.passed_candidates[0]
    assert passed_item.full_name == "Aarav"
    assert passed_item.matched_secondary_skills == ["aws"]
    assert passed_item.weighted_embedding_part == 0.504
    assert passed_item.weighted_keyword_part == 0.312
    assert "0.60" in passed_item.score_formula and "0.40" in passed_item.score_formula
    assert len(res.rejected_candidates) == 1
    assert res.rejected_candidates[0].missing_mandatory_skills == ["postgresql"]


def test_evaluate_job_applications_runs_stage1_and_stage2(monkeypatch):
    job_id = uuid.uuid4()
    job = SimpleNamespace(id=job_id, title="Backend Engineer")
    app_pass = SimpleNamespace(id=uuid.uuid4())
    app_fail = SimpleNamespace(id=uuid.uuid4())

    class _FakeScalars:
        def __init__(self, items):
            self._items = items

        def __iter__(self):
            return iter(self._items)

    class _FakeDB:
        committed = False

        def get(self, model, key):
            return job if key == job_id else None

        def scalars(self, stmt):
            return _FakeScalars([app_pass, app_fail])

        def commit(self):
            self.committed = True

    monkeypatch.setattr(
        screening,
        "evaluate_application_gatekeeper",
        lambda db, aid: SimpleNamespace(passed=(aid == app_pass.id)),
    )
    scored = []
    monkeypatch.setattr(
        screening,
        "score_application",
        lambda db, aid, **kw: scored.append((aid, kw)),
    )

    db = _FakeDB()
    out = screening.evaluate_job_applications(job_id=job_id, payload=EvaluateJobRequest(), db=db)
    assert db.committed is True
    assert out.evaluated == 2
    assert out.passed == 1
    assert out.rejected == 1
    assert len(scored) == 1 and scored[0][0] == app_pass.id


def test_list_ranked_candidates_auto_evaluates_pending_rows(monkeypatch):
    job_id = uuid.uuid4()
    job = SimpleNamespace(
        id=job_id,
        title="Backend Engineer",
        min_experience_years=2.0,
        mandatory_skills=["python"],
        secondary_skills=[],
        structured_json={"core_skills": ["python"], "secondary_skills": []},
        raw_description="Python engineer",
    )
    cand = SimpleNamespace(
        id=uuid.uuid4(),
        full_name="Priya",
        email="priya@example.com",
        location="Remote",
        experience_years=3.0,
        normalized_skills=["python"],
        structured_json={"title_or_role": "Python Engineer", "core_skills": ["python"]},
    )
    pending_app = SimpleNamespace(
        id=uuid.uuid4(),
        job_id=job_id,
        candidate_id=cand.id,
        gatekeeper_status=GatekeeperStatus.PENDING,
        gatekeeper_reason=None,
        embedding_score=0.0,
        keyword_score=0.0,
        final_score=0.0,
        stage=ApplicationStage.PARSED,
        created_at=datetime.now(timezone.utc),
    )

    class _FakeExec:
        def all(self):
            return [(pending_app, cand)]

    class _FakeDB:
        committed = False

        def get(self, model, key):
            return job if key == job_id else None

        def execute(self, stmt):
            return _FakeExec()

        def commit(self):
            self.committed = True

    def fake_gk(db, aid):
        pending_app.gatekeeper_status = GatekeeperStatus.PASS
        pending_app.gatekeeper_reason = "Passed all hard constraints"
        return SimpleNamespace(passed=True)

    def fake_score(db, aid, **kw):
        pending_app.embedding_score = 0.80
        pending_app.keyword_score = 0.90
        pending_app.final_score = 0.84
        pending_app.stage = ApplicationStage.SCREENED

    monkeypatch.setattr(screening, "evaluate_application_gatekeeper", fake_gk)
    monkeypatch.setattr(screening, "score_application", fake_score)

    db = _FakeDB()
    res = screening.list_ranked_candidates(job_id=job_id, db=db)
    assert db.committed is True
    assert len(res.passed_candidates) == 1
    assert res.passed_candidates[0].final_score == 0.84
    assert res.passed_candidates[0].stage == ApplicationStage.SCREENED

