"""Module 2 sheet sync tests: CSV/XLSX parsing, validation, and live export."""

from datetime import date, time
from pathlib import Path
from types import SimpleNamespace
import uuid

import pandas as pd
import pytest

from backend.db.models import SlotStatus
from backend.services import sheet_sync, skill_normalizer
from backend.services.skill_taxonomy import iter_alias_rows


@pytest.fixture(autouse=True)
def _builtin_taxonomy(tmp_path, monkeypatch):
    skill_normalizer.set_alias_map(dict(iter_alias_rows()))
    monkeypatch.setattr(sheet_sync, "sheet_storage_dir", lambda: tmp_path)
    yield
    skill_normalizer.invalidate_cache()


def test_read_sheet_dataframe_accepts_aliases():
    csv_bytes = (
        b"Employee_ID,Interviewer Name,Email,Skills,Slot Date,Start,End,Status\n"
        b"EMP101,Priya Nair,priya@company.com,\"Python, Postgres\",2026-12-10,10:00,11:00,AVAILABLE\n"
    )
    df = sheet_sync.read_sheet_dataframe("panel.csv", csv_bytes)
    assert list(df.columns) == [
        "emp_id",
        "name",
        "email",
        "expertise_skills",
        "date",
        "start_time",
        "end_time",
        "status",
    ]
    assert len(df) == 1


def test_read_sheet_dataframe_rejects_bad_format_and_missing_cols():
    with pytest.raises(sheet_sync.SheetValidationError):
        sheet_sync.read_sheet_dataframe("bad.txt", b"hello")

    with pytest.raises(sheet_sync.SheetValidationError, match="Missing required columns"):
        sheet_sync.read_sheet_dataframe("missing.csv", b"emp_id,name\n1,Priya\n")


def test_parse_date_and_time_variants():
    assert sheet_sync._parse_date("2026-12-10") == date(2026, 12, 10)
    assert sheet_sync._parse_date("12/8/2026") == date(2026, 12, 8)
    assert sheet_sync._parse_time("10:00") == time(10, 0)
    assert sheet_sync._parse_time("02:30 PM") == time(14, 30)
    assert sheet_sync._parse_time("10:00:00 am") == time(10, 0)
    with pytest.raises(ValueError, match="Expected a time value"):
        sheet_sync._parse_time("1899-12-30")


def test_export_latest_sheet_pushes_to_google_sheet_without_local_files(tmp_path, monkeypatch):
    from backend.services import google_sheet_sync

    slot_id = uuid.uuid4()
    iv_id = uuid.uuid4()
    cand_id = uuid.uuid4()
    job_id = uuid.uuid4()

    slot = SimpleNamespace(
        id=slot_id,
        interviewer_id=iv_id,
        slot_date=date(2026, 12, 10),
        start_time=time(10, 0),
        end_time=time(11, 0),
        status=SlotStatus.BOOKED,
    )
    interviewer = SimpleNamespace(
        id=iv_id,
        external_emp_id="EMP101",
        name="Priya Nair",
        email="priya@company.com",
        expertise_skills=["python", "postgresql"],
    )
    interview = SimpleNamespace(
        slot_ids=[slot_id],
        candidate_id=cand_id,
        job_id=job_id,
    )
    cand = SimpleNamespace(id=cand_id, full_name="Aarav Sharma")
    job = SimpleNamespace(id=job_id, title="Backend Engineer")

    class _FakeExecResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class _FakeDB:
        def __init__(self):
            self.calls = 0

        def scalar(self, stmt):
            return None

        def execute(self, stmt):
            self.calls += 1
            if self.calls == 1:
                return _FakeExecResult([(slot, interviewer)])
            return _FakeExecResult([(interview, cand, job)])

    pushed = []
    monkeypatch.setattr(
        google_sheet_sync,
        "push_slots_to_active_google_sheet",
        lambda db, records=None: (pushed.append(records) or ("WRITE_OK", "ok")),
    )

    res = sheet_sync.export_latest_sheet(_FakeDB())
    assert res == "google_sheet:WRITE_OK"
    assert len(pushed) == 1
    assert pushed[0][0]["status"] == "BOOKED"
    assert pushed[0][0]["assigned_interview"] == "Aarav Sharma — Backend Engineer"
    # No local xlsx/csv files created in tmp_path
    assert list(Path(tmp_path).iterdir()) == []

    # In-memory rendering works without disk writes
    csv_bytes = sheet_sync.render_availability_bytes(
        _FakeDB(), fmt="csv"
    )
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    assert df.loc[0, "assigned_interview"] == "Aarav Sharma — Backend Engineer"

