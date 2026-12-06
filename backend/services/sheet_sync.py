"""Interviewer availability Excel/CSV ingestion & live sheet regeneration.

Expected columns:
    emp_id | name | email | expertise_skills | date | start_time | end_time | status
"""

import io
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import PROJECT_ROOT, settings
from backend.db.models import Application, Candidate, Interview, Interviewer, InterviewerSlot, Job, SlotStatus
from backend.services.skill_normalizer import normalize_skills

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("emp_id", "name", "email", "expertise_skills", "date", "start_time", "end_time")
VALID_STATUSES = {SlotStatus.AVAILABLE, SlotStatus.BOOKED, SlotStatus.BLOCKED}
SUPPORTED_SHEET_EXTENSIONS = {".xlsx", ".xls", ".csv"}

EXPORT_COLUMNS = [
    "emp_id",
    "name",
    "email",
    "expertise_skills",
    "date",
    "start_time",
    "end_time",
    "status",
    "assigned_interview",
]

_COLUMN_ALIASES = {
    "employee_id": "emp_id",
    "empid": "emp_id",
    "interviewer_id": "emp_id",
    "interviewer_name": "name",
    "full_name": "name",
    "skills": "expertise_skills",
    "expertise": "expertise_skills",
    "slot_date": "date",
    "start": "start_time",
    "end": "end_time",
}


class SheetValidationError(ValueError):
    pass


@dataclass
class SheetUploadResult:
    batch_id: uuid.UUID
    rows_read: int
    interviewers_upserted: int
    slots_upserted: int
    preserved_booked: int
    warnings: list[str]
    latest_sheet_path: str


def _normalize_col(col: str) -> str:
    key = re.sub(r"[\s\-]+", "_", str(col).strip().lower())
    return _COLUMN_ALIASES.get(key, key)


def _parse_date(val) -> date:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if pd.isna(val):
        raise ValueError("Missing date")
    parsed = pd.to_datetime(str(val).strip(), errors="raise")
    return parsed.date()


def _parse_time(val) -> time:
    if isinstance(val, datetime):
        return val.time().replace(second=0, microsecond=0)
    if isinstance(val, time):
        return val.replace(second=0, microsecond=0)
    if pd.isna(val):
        raise ValueError("Missing time")
    text_val = str(val).strip()
    if not text_val:
        raise ValueError("Missing time")
    # Reject bare date strings like '1899-12-30' or '2026-12-08' (they carry no time component)
    if ":" not in text_val and "am" not in text_val.lower() and "pm" not in text_val.lower():
        raise ValueError(f"Expected a time value (HH:MM), got '{text_val}'")
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p", "%I:%M:%S %p", "%I:%M:%S%p"):
        try:
            return datetime.strptime(text_val, fmt).time().replace(second=0, microsecond=0)
        except ValueError:
            continue
    parsed = pd.to_datetime(text_val, errors="raise")
    return parsed.time().replace(second=0, microsecond=0)


def normalize_sheet_dataframe(df: pd.DataFrame, *, allow_empty_rows: bool = False) -> pd.DataFrame:
    if df.empty and not allow_empty_rows:
        raise SheetValidationError("Uploaded availability sheet contains no rows.")

    normalized = df.rename(columns={c: _normalize_col(c) for c in df.columns})
    missing = [c for c in REQUIRED_COLUMNS if c not in normalized.columns]
    if missing:
        raise SheetValidationError(f"Missing required columns: {', '.join(missing)}")
    if "status" not in normalized.columns:
        normalized["status"] = SlotStatus.AVAILABLE
    return normalized


def read_sheet_dataframe(filename: str, data: bytes) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_SHEET_EXTENSIONS:
        raise SheetValidationError(f"Unsupported sheet format '{ext}'. Upload .xlsx, .xls, or .csv.")
    buf = io.BytesIO(data)
    try:
        df = pd.read_csv(buf) if ext == ".csv" else pd.read_excel(buf)
    except Exception as exc:
        raise SheetValidationError(f"Could not read sheet: {exc}") from exc

    return normalize_sheet_dataframe(df)


def sheet_storage_dir() -> Path:
    path = PROJECT_ROOT / settings.sheet_storage_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_sheet_paths() -> tuple[Path, Path]:
    base = sheet_storage_dir()
    return base / "interviewer_availability_latest.xlsx", base / "interviewer_availability_latest.csv"


def ingest_availability_dataframe(
    db: Session,
    df: pd.DataFrame,
    *,
    push_to_google: bool = True,
) -> SheetUploadResult:
    """Upsert interviewers & slots from a normalized DataFrame into PostgreSQL."""
    batch_id = uuid.uuid4()
    warnings: list[str] = []
    seen_interviewers: set[uuid.UUID] = set()
    slots_upserted = 0
    preserved_booked = 0

    # Track only actually modified or inserted slots to avoid needless DB row locks.
    parsed_entries = []
    for idx, row in df.iterrows():
        row_num = int(idx) + 2
        emp_id = str(row["emp_id"]).strip() if not pd.isna(row["emp_id"]) else ""
        name = str(row["name"]).strip() if not pd.isna(row["name"]) else ""
        email = str(row["email"]).strip().lower() if not pd.isna(row["email"]) else ""
        if not emp_id or not name or "@" not in email:
            warnings.append(f"Row {row_num}: skipped (invalid emp_id, name, or email)")
            continue

        try:
            slot_date = _parse_date(row["date"])
            start_t = _parse_time(row["start_time"])
            end_t = _parse_time(row["end_time"])
        except Exception as exc:
            warnings.append(f"Row {row_num}: skipped (invalid date/time: {exc})")
            continue

        if end_t <= start_t:
            warnings.append(f"Row {row_num}: skipped (end_time {end_t} <= start_time {start_t})")
            continue

        raw_status = (
            str(row["status"]).strip().upper()
            if not pd.isna(row["status"]) and str(row["status"]).strip()
            else SlotStatus.AVAILABLE
        )
        if raw_status not in VALID_STATUSES:
            warnings.append(f"Row {row_num}: unknown status '{raw_status}', defaulted to AVAILABLE")
            raw_status = SlotStatus.AVAILABLE

        raw_skills = "" if pd.isna(row["expertise_skills"]) else str(row["expertise_skills"])
        skills = normalize_skills([raw_skills])
        parsed_entries.append((emp_id, name, email, skills, slot_date, start_t, end_t, raw_status))

    # Deterministic order prevents lock-order deadlocks across concurrent workers.
    parsed_entries.sort(key=lambda item: (item[0], item[4], item[5], item[6]))

    for emp_id, name, email, skills, slot_date, start_t, end_t, raw_status in parsed_entries:
        interviewer = db.scalar(
            select(Interviewer).where(
                (Interviewer.external_emp_id == emp_id) | (Interviewer.email == email)
            )
        )
        if interviewer is None:
            interviewer = Interviewer(
                external_emp_id=emp_id,
                name=name,
                email=email,
                expertise_skills=skills,
            )
            db.add(interviewer)
            db.flush()
        else:
            if (
                interviewer.external_emp_id != emp_id
                or interviewer.name != name
                or interviewer.email != email
                or list(interviewer.expertise_skills or []) != skills
            ):
                interviewer.external_emp_id = emp_id
                interviewer.name = name
                interviewer.email = email
                interviewer.expertise_skills = skills
                db.flush()

        seen_interviewers.add(interviewer.id)

        existing_slot = db.scalar(
            select(InterviewerSlot).where(
                InterviewerSlot.interviewer_id == interviewer.id,
                InterviewerSlot.slot_date == slot_date,
                InterviewerSlot.start_time == start_t,
                InterviewerSlot.end_time == end_t,
            )
        )
        if existing_slot is None:
            db.add(
                InterviewerSlot(
                    interviewer_id=interviewer.id,
                    slot_date=slot_date,
                    start_time=start_t,
                    end_time=end_t,
                    status=raw_status,
                    sheet_batch_id=batch_id,
                )
            )
            slots_upserted += 1
        else:
            if existing_slot.status == SlotStatus.BOOKED:
                # Preserve booked slots so re-syncing never overwrites confirmed interviews.
                preserved_booked += 1
            elif existing_slot.status != raw_status:
                existing_slot.status = raw_status
                existing_slot.sheet_batch_id = batch_id
                slots_upserted += 1

    db.flush()
    sync_status = export_latest_sheet(db, sync_google_sheet=push_to_google)
    return SheetUploadResult(
        batch_id=batch_id,
        rows_read=len(df),
        interviewers_upserted=len(seen_interviewers),
        slots_upserted=slots_upserted,
        preserved_booked=preserved_booked,
        warnings=warnings,
        latest_sheet_path=sync_status,
    )


def ingest_availability_sheet(db: Session, filename: str, data: bytes) -> SheetUploadResult:
    """Parse an uploaded Excel/CSV sheet and upsert interviewers + slots into PostgreSQL."""
    df = read_sheet_dataframe(filename, data)
    return ingest_availability_dataframe(db, df, push_to_google=True)


def build_availability_export_records(db: Session) -> list[dict]:
    """Query current slots & interviews into canonical export rows."""
    rows = db.execute(
        select(InterviewerSlot, Interviewer)
        .join(Interviewer, Interviewer.id == InterviewerSlot.interviewer_id)
        .order_by(InterviewerSlot.slot_date.asc(), InterviewerSlot.start_time.asc(), Interviewer.name.asc())
    ).all()

    booked_labels: dict[uuid.UUID, str] = {}
    interviews = db.execute(
        select(Interview, Candidate, Job)
        .join(Candidate, Candidate.id == Interview.candidate_id)
        .join(Job, Job.id == Interview.job_id)
    ).all()
    for iv, cand, job in interviews:
        label = f"{cand.full_name} — {job.title}"
        for sid in iv.slot_ids or []:
            booked_labels[sid] = label

    return [
        {
            "emp_id": interviewer.external_emp_id,
            "name": interviewer.name,
            "email": interviewer.email,
            "expertise_skills": ", ".join(interviewer.expertise_skills or []),
            "date": slot.slot_date.isoformat(),
            "start_time": slot.start_time.strftime("%H:%M"),
            "end_time": slot.end_time.strftime("%H:%M"),
            "status": slot.status,
            "assigned_interview": booked_labels.get(slot.id, ""),
        }
        for slot, interviewer in rows
    ]


def export_latest_sheet(db: Session, *, sync_google_sheet: bool = True) -> str:
    """Push current interviewer_slots state directly to the connected Google Sheet (no local sheet files)."""
    if sync_google_sheet and hasattr(db, "scalar"):
        try:
            from backend.services.google_sheet_sync import push_slots_to_active_google_sheet

            records = build_availability_export_records(db)
            status_code, _ = push_slots_to_active_google_sheet(db, records=records)
            return f"google_sheet:{status_code}"
        except Exception as exc:
            logger.warning("Google Sheet write-back skipped/failed: %s", exc)
            return "google_sheet:ERROR"
    return "postgres_only"


def render_availability_bytes(db: Session, fmt: str = "xlsx") -> bytes:
    """Render current schedule to in-memory XLSX or CSV bytes without writing to local disk."""
    records = build_availability_export_records(db)
    out_df = pd.DataFrame(records, columns=EXPORT_COLUMNS)
    buf = io.BytesIO()
    if fmt == "csv":
        out_df.to_csv(buf, index=False)
    else:
        out_df.to_excel(buf, index=False)
    return buf.getvalue()
