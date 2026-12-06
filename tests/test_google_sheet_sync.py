"""Module 2 Google Sheet two-way sync and HR manual schedule update tests."""

from datetime import date, time
from types import SimpleNamespace
import uuid

import pytest

from backend.agents import scheduler_agent
from backend.config import settings
from backend.db.models import ApplicationStage, SlotStatus
from backend.main import app
from backend.services import google_sheet_sync as gsync


def test_parse_google_sheet_url_variants():
    sid, gid = gsync.parse_google_sheet_url(
        "https://docs.google.com/spreadsheets/d/1AbCDefGhi_12345-xyz/edit#gid=987654"
    )
    assert sid == "1AbCDefGhi_12345-xyz"
    assert gid == "987654"

    sid2, gid2 = gsync.parse_google_sheet_url(
        "https://docs.google.com/spreadsheets/d/1AbCDefGhi_12345-xyz/edit?usp=sharing"
    )
    assert sid2 == "1AbCDefGhi_12345-xyz"
    assert gid2 is None

    with pytest.raises(gsync.GoogleSheetSyncError):
        gsync.parse_google_sheet_url("https://example.com/not-a-sheet")


def test_permission_error_produces_clear_share_message(monkeypatch):
    monkeypatch.setattr(gsync, "get_service_account_email", lambda: "bot@proj.iam.gserviceaccount.com")
    monkeypatch.setattr(gsync, "_open_worksheet", lambda *a, **k: (_ for _ in ()).throw(PermissionError()))
    monkeypatch.setattr(gsync, "_probe_sheets_api_error", lambda sid: None)

    with pytest.raises(gsync.GoogleSheetSyncError, match="bot@proj.iam.gserviceaccount.com"):
        gsync.fetch_google_sheet_dataframe("1AbC")


def test_permission_error_surfaces_service_disabled_detail(monkeypatch):
    monkeypatch.setattr(gsync, "get_service_account_email", lambda: "bot@proj.iam.gserviceaccount.com")
    monkeypatch.setattr(gsync, "_open_worksheet", lambda *a, **k: (_ for _ in ()).throw(PermissionError()))
    monkeypatch.setattr(
        gsync,
        "_probe_sheets_api_error",
        lambda sid: "Google API 403: Google Sheets API has not been used in project 544342299219 before or it is disabled.",
    )

    with pytest.raises(gsync.GoogleSheetSyncError, match="544342299219"):
        gsync.fetch_google_sheet_dataframe("1AbC")


def test_values_to_dataframe_handles_blank_leading_row_and_col(monkeypatch):
    class _FakeWS:
        def get_all_values(self):
            return [
                ["", "", "", "", "", "", "", "", ""],
                ["", "emp_id", "name", "email", "expertise_skills", "date", "start_time", "end_time", "status"],
                ["", "EMP101", "Priya Nair", "priya@company.com", "python, fastapi", "2026-12-08", "10:00", "11:00", "AVAILABLE"],
            ]

    monkeypatch.setattr(gsync, "_open_worksheet", lambda *a, **k: _FakeWS())
    df = gsync.fetch_google_sheet_dataframe("1AbC")
    assert len(df) == 1
    assert df.loc[0, "emp_id"] == "EMP101"
    assert df.loc[0, "name"] == "Priya Nair"


def test_values_to_dataframe_handles_single_column_csv_paste(monkeypatch):
    class _FakeWS:
        def get_all_values(self):
            return [
                ["emp_id,name,email,expertise_skills,date,start_time,end_time,status"],
                ['EMP101,Priya Nair,priya@company.com,"python,fastapi",2026-12-08,10:00,11:00,AVAILABLE'],
            ]

    monkeypatch.setattr(gsync, "_open_worksheet", lambda *a, **k: _FakeWS())
    df = gsync.fetch_google_sheet_dataframe("1AbC")
    assert len(df) == 1
    assert df.loc[0, "emp_id"] == "EMP101"


def test_fetch_google_sheet_public_csv_fallback(monkeypatch):
    monkeypatch.setattr(settings, "google_service_account_json", None)
    csv_body = (
        "emp_id,name,email,expertise_skills,date,start_time,end_time,status\n"
        "EMP101,Priya Nair,priya@company.com,\"python,fastapi\",2026-12-08,10:00,11:00,AVAILABLE\n"
    )

    class _Resp:
        status_code = 200
        text = csv_body

    monkeypatch.setattr(gsync.requests, "get", lambda url, timeout=20: _Resp())
    df = gsync.fetch_google_sheet_dataframe("1AbCDefGhi_12345-xyz", gid="0")
    assert len(df) == 1
    assert df.loc[0, "emp_id"] == "EMP101"
    assert df.loc[0, "status"] == "AVAILABLE"


def test_push_to_google_sheet_without_credentials_records_status(monkeypatch):
    monkeypatch.setattr(settings, "google_service_account_json", None)
    cfg = SimpleNamespace(
        spreadsheet_id="1AbC",
        worksheet_name=None,
        gid=None,
        last_sync_status="CONNECTED",
        last_sync_message=None,
        last_synced_at=None,
    )

    class _FakeDB:
        def scalar(self, stmt):
            return cfg

        def flush(self):
            pass

    status_code, msg = gsync.push_slots_to_active_google_sheet(_FakeDB(), records=[])
    assert status_code == "CREDENTIALS_REQUIRED"
    assert cfg.last_sync_status == "CREDENTIALS_REQUIRED"
    assert "GOOGLE_SERVICE_ACCOUNT_JSON" in msg


def test_push_to_google_sheet_writes_rows_via_worksheet(monkeypatch):
    cfg = SimpleNamespace(
        spreadsheet_id="1AbC",
        worksheet_name="Schedule",
        gid=None,
        last_sync_status="CONNECTED",
        last_sync_message=None,
        last_synced_at=None,
    )
    writes = {}

    class _FakeWS:
        def get_all_values(self):
            return [
                ["", "", "", "", "", "", "", "", "", ""],
                ["", "emp_id", "name", "email", "expertise_skills", "date", "start_time", "end_time", "status", "assigned_interview"],
                ["", "EMP101", "Priya", "priya@company.com", "python", "12/8/2026", "10:00:00 am", "11:00:00 am", "AVAILABLE", ""],
            ]

        def clear(self):
            raise AssertionError("push must update in place without clearing table formatting")

        def batch_update(self, data, value_input_option="RAW"):
            writes["batch"] = data
            writes["value_input_option"] = value_input_option

    monkeypatch.setattr(gsync, "get_service_account_email", lambda: "bot@proj.iam.gserviceaccount.com")
    monkeypatch.setattr(gsync, "_open_worksheet", lambda *a, **k: _FakeWS())

    class _FakeDB:
        def scalar(self, stmt):
            return cfg

        def flush(self):
            pass

    records = [
        {
            "emp_id": "EMP101",
            "name": "Priya",
            "email": "priya@company.com",
            "expertise_skills": "python",
            "date": "2026-12-08",
            "start_time": "10:00",
            "end_time": "11:00",
            "status": "BOOKED",
            "assigned_interview": "Aarav — Backend Engineer",
        }
    ]
    status_code, _ = gsync.push_slots_to_active_google_sheet(_FakeDB(), records=records)
    assert status_code == "WRITE_OK"
    assert cfg.last_sync_status == "WRITE_OK"
    assert writes["value_input_option"] == "RAW"
    # Row 3 (1-based) in Columns I (status) and J (assigned_interview) updated in place
    assert writes["batch"] == [
        {"range": "I3", "values": [["BOOKED"]]},
        {"range": "J3", "values": [["Aarav — Backend Engineer"]]},
    ]


def test_hr_update_slot_and_cancel_interview_sync_sheet(monkeypatch):
    slot_id = uuid.uuid4()
    iv_id = uuid.uuid4()
    app_id = uuid.uuid4()

    slot = SimpleNamespace(id=slot_id, status=SlotStatus.AVAILABLE)
    booked_slot = SimpleNamespace(id=uuid.uuid4(), status=SlotStatus.BOOKED)
    application = SimpleNamespace(id=app_id, stage=ApplicationStage.SCHEDULED)
    interview = SimpleNamespace(
        id=iv_id,
        application_id=app_id,
        slot_ids=[booked_slot.id],
        scheduled_date=date(2026, 12, 8),
        start_time=time(10, 0),
        end_time=time(11, 0),
    )

    class _FakeDB:
        deleted = []

        def get(self, model, key):
            if key == slot_id:
                return slot
            if key == booked_slot.id:
                return booked_slot
            if key == iv_id:
                return interview
            if key == app_id:
                return application
            return None

        def delete(self, obj):
            self.deleted.append(obj)

        def flush(self):
            pass

    exports = []
    monkeypatch.setattr(scheduler_agent, "export_latest_sheet", lambda db: exports.append(True) or "latest.xlsx")

    db = _FakeDB()
    updated_slot, _ = scheduler_agent.update_slot_status(db, slot_id, SlotStatus.BLOCKED)
    assert updated_slot.status == SlotStatus.BLOCKED
    assert len(exports) == 1

    # Booked slot cannot be blocked directly
    with pytest.raises(ValueError, match="currently BOOKED"):
        scheduler_agent.update_slot_status(db, booked_slot.id, SlotStatus.BLOCKED)

    # Cancelling interview frees slot and restores SHORTLISTED stage
    scheduler_agent.cancel_interview(db, iv_id)
    assert booked_slot.status == SlotStatus.AVAILABLE
    assert application.stage == ApplicationStage.SHORTLISTED
    assert interview in db.deleted
    assert len(exports) == 2


def test_google_sheet_and_hr_update_routes_registered():
    paths = set(app.openapi()["paths"].keys())
    expected = {
        "/api/v1/interviewers/google-sheet",
        "/api/v1/interviewers/google-sheet/sync",
        "/api/v1/interviewers/google-sheet/push",
        "/api/v1/interviewers/slots/{slot_id}",
        "/api/v1/jobs/{job_id}/interviews/{interview_id}",
    }
    assert expected <= paths


def test_auto_sync_and_schedule_if_due_pulls_schedules_and_respects_cooldown(monkeypatch):
    from backend.graphs import scheduling_graph

    gsync._LAST_AUTO_SYNC_MONO = 0.0
    cfg = SimpleNamespace(spreadsheet_id="1AbC")

    class _FakeDB:
        committed = False

        def scalar(self, stmt):
            return cfg

        def commit(self):
            self.committed = True

    pulls = []
    scheds = []
    monkeypatch.setattr(gsync, "get_active_google_sheet_config", lambda db: cfg)
    monkeypatch.setattr(
        gsync,
        "pull_from_active_google_sheet",
        lambda db: pulls.append(True) or SimpleNamespace(slots_upserted=5),
    )
    monkeypatch.setattr(
        scheduling_graph,
        "auto_schedule_qualified_applications",
        lambda db, skip_initial_sheet_sync=True: scheds.append(skip_initial_sheet_sync) or [{"interview_id": "iv-1"}],
    )

    db = _FakeDB()
    first = gsync.auto_sync_and_schedule_if_due(db, min_interval_seconds=10.0)
    assert first == {"slots_upserted": 5, "scheduled_count": 1, "waitlisted_count": 0}
    assert db.committed is True
    assert pulls == [True]
    assert scheds == [True]

    # Second call within cooldown window is skipped cleanly
    second = gsync.auto_sync_and_schedule_if_due(db, min_interval_seconds=10.0)
    assert second is None
    assert len(pulls) == 1


def test_update_slot_to_available_triggers_auto_scheduler(monkeypatch):
    from backend.api.v1 import interviewers
    from backend.schemas.module2 import SlotStatusUpdateRequest

    slot_id = uuid.uuid4()
    iv_id = uuid.uuid4()
    slot = SimpleNamespace(
        id=slot_id,
        interviewer_id=iv_id,
        slot_date=date(2026, 12, 8),
        start_time=time(10, 0),
        end_time=time(11, 0),
        status=SlotStatus.AVAILABLE,
    )
    iv = SimpleNamespace(
        id=iv_id,
        external_emp_id="EMP104",
        name="Vikram",
        email="vikram@company.com",
        expertise_skills=["python"],
    )

    class _FakeDB:
        committed = False
        refreshed = False

        def commit(self):
            self.committed = True

        def refresh(self, obj):
            self.refreshed = True

        def get(self, model, key):
            return iv if key == iv_id else None

    auto_calls = []
    monkeypatch.setattr(interviewers, "update_slot_status", lambda db, sid, st: (slot, "google_sheet:WRITE_OK"))
    monkeypatch.setattr(
        interviewers,
        "auto_schedule_qualified_applications",
        lambda db, skip_initial_sheet_sync=True: auto_calls.append(skip_initial_sheet_sync) or [],
    )

    db = _FakeDB()
    res = interviewers.update_interviewer_slot(
        slot_id=slot_id,
        payload=SlotStatusUpdateRequest(status=SlotStatus.AVAILABLE),
        db=db,
    )
    assert db.committed is True
    assert db.refreshed is True
    assert auto_calls == [True]
    assert res.status == SlotStatus.AVAILABLE

