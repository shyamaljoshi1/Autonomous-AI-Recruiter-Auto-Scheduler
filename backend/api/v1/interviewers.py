"""Module 2 interviewer availability sheet upload, live export download, and slot listing."""

import io
import logging
from pathlib import Path
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.agents.scheduler_agent import update_slot_status
from backend.config import settings
from backend.db.models import ApplicationStage, Interviewer, InterviewerSlot, SlotStatus
from backend.db.session import get_db
from backend.graphs.scheduling_graph import auto_schedule_qualified_applications
from backend.schemas.module2 import (
    GoogleSheetConnectRequest,
    GoogleSheetStatusResponse,
    InterviewerSlotItem,
    SheetUploadResponse,
    SlotStatusUpdateRequest,
)
from backend.services.google_sheet_sync import (
    GoogleSheetSyncError,
    auto_sync_and_schedule_if_due,
    connect_google_sheet,
    get_active_google_sheet_config,
    get_service_account_email,
    pull_from_active_google_sheet,
    push_slots_to_active_google_sheet,
)

logger = logging.getLogger(__name__)
from backend.services.sheet_sync import (
    SUPPORTED_SHEET_EXTENSIONS,
    SheetValidationError,
    ingest_availability_sheet,
    render_availability_bytes,
)

router = APIRouter(prefix="/interviewers", tags=["interviewers"])


@router.post("/upload-sheet", response_model=SheetUploadResponse)
def upload_availability_sheet(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> SheetUploadResponse:
    filename = file.filename or "availability.xlsx"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_SHEET_EXTENSIONS:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Upload a {', '.join(sorted(SUPPORTED_SHEET_EXTENSIONS))} file",
        )
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Sheet exceeds upload size limit")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty file")

    try:
        res = ingest_availability_sheet(db, filename, data)
        db.commit()
    except SheetValidationError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    return SheetUploadResponse(
        batch_id=res.batch_id,
        rows_read=res.rows_read,
        interviewers_upserted=res.interviewers_upserted,
        slots_upserted=res.slots_upserted,
        preserved_booked=res.preserved_booked,
        warnings=res.warnings,
        latest_sheet_path=res.latest_sheet_path,
    )


@router.get("/download-sheet")
def download_availability_sheet(
    fmt: str = Query("xlsx", alias="format", pattern="^(xlsx|csv)$"),
    db: Session = Depends(get_db),
):
    payload = render_availability_bytes(db, fmt=fmt)
    if fmt == "csv":
        return StreamingResponse(
            io.BytesIO(payload),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="interviewer_availability_latest.csv"'},
        )
    return StreamingResponse(
        io.BytesIO(payload),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="interviewer_availability_latest.xlsx"'},
    )


@router.get("/slots", response_model=list[InterviewerSlotItem])
def list_interviewer_slots(
    status_filter: str | None = Query(None, alias="status", pattern="^(AVAILABLE|BOOKED|BLOCKED)$"),
    db: Session = Depends(get_db),
) -> list[InterviewerSlotItem]:
    try:
        auto_sync_and_schedule_if_due(db, min_interval_seconds=2.0)
    except Exception as exc:
        logger.warning("On-demand Google Sheet auto-sync skipped: %s", exc)

    stmt = (
        select(InterviewerSlot, Interviewer)
        .join(Interviewer, Interviewer.id == InterviewerSlot.interviewer_id)
        .order_by(InterviewerSlot.slot_date.asc(), InterviewerSlot.start_time.asc(), Interviewer.name.asc())
    )
    if status_filter:
        stmt = stmt.where(InterviewerSlot.status == status_filter)
    rows = db.execute(stmt).all()
    return [
        InterviewerSlotItem(
            slot_id=slot.id,
            interviewer_id=iv.id,
            emp_id=iv.external_emp_id,
            name=iv.name,
            email=iv.email,
            expertise_skills=list(iv.expertise_skills or []),
            slot_date=slot.slot_date,
            start_time=slot.start_time,
            end_time=slot.end_time,
            status=slot.status,
        )
        for slot, iv in rows
    ]


def _build_gsheet_status(
    db: Session,
    upload_res=None,
    *,
    auto_scheduled_count: int = 0,
    auto_waitlisted_count: int = 0,
) -> GoogleSheetStatusResponse:
    cfg = get_active_google_sheet_config(db)
    sa_email = get_service_account_email()
    if cfg is None:
        return GoogleSheetStatusResponse(
            connected=False,
            write_access_configured=sa_email is not None,
            service_account_email=sa_email,
        )
    summary = (
        SheetUploadResponse(
            batch_id=upload_res.batch_id,
            rows_read=upload_res.rows_read,
            interviewers_upserted=upload_res.interviewers_upserted,
            slots_upserted=upload_res.slots_upserted,
            preserved_booked=upload_res.preserved_booked,
            warnings=upload_res.warnings,
            latest_sheet_path=upload_res.latest_sheet_path,
        )
        if upload_res is not None
        else None
    )
    return GoogleSheetStatusResponse(
        connected=True,
        sheet_url=cfg.sheet_url,
        spreadsheet_id=cfg.spreadsheet_id,
        worksheet_name=cfg.worksheet_name,
        gid=cfg.gid,
        write_access_configured=sa_email is not None,
        service_account_email=sa_email,
        last_synced_at=cfg.last_synced_at,
        last_sync_status=cfg.last_sync_status,
        last_sync_message=cfg.last_sync_message,
        upload_summary=summary,
        auto_scheduled_count=auto_scheduled_count,
        auto_waitlisted_count=auto_waitlisted_count,
    )


@router.get("/google-sheet", response_model=GoogleSheetStatusResponse)
def get_google_sheet_status(db: Session = Depends(get_db)) -> GoogleSheetStatusResponse:
    return _build_gsheet_status(db)


@router.post("/google-sheet", response_model=GoogleSheetStatusResponse)
def connect_google_sheet_endpoint(
    payload: GoogleSheetConnectRequest,
    db: Session = Depends(get_db),
) -> GoogleSheetStatusResponse:
    try:
        _, upload_res = connect_google_sheet(
            db,
            sheet_url=payload.sheet_url,
            worksheet_name=payload.worksheet_name,
            sync_immediately=payload.sync_immediately,
        )
        db.commit()
    except (GoogleSheetSyncError, SheetValidationError) as exc:
        db.commit()  # persist error message on config if created, or clean rollback if invalid URL
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    scheduled_cnt = 0
    waitlisted_cnt = 0
    if payload.auto_schedule_qualified:
        sched_results = auto_schedule_qualified_applications(db, skip_initial_sheet_sync=True)
        scheduled_cnt = sum(1 for r in sched_results if r.get("interview_id"))
        waitlisted_cnt = sum(1 for r in sched_results if not r.get("interview_id"))
    return _build_gsheet_status(
        db,
        upload_res=upload_res,
        auto_scheduled_count=scheduled_cnt,
        auto_waitlisted_count=waitlisted_cnt,
    )


@router.post("/google-sheet/sync", response_model=GoogleSheetStatusResponse)
def sync_from_google_sheet_endpoint(
    auto_schedule_qualified: bool = Query(True),
    db: Session = Depends(get_db),
) -> GoogleSheetStatusResponse:
    if get_active_google_sheet_config(db) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No Google Sheet link connected yet.")
    try:
        upload_res = pull_from_active_google_sheet(db)
        db.commit()
    except (GoogleSheetSyncError, SheetValidationError) as exc:
        db.commit()
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    scheduled_cnt = 0
    waitlisted_cnt = 0
    if auto_schedule_qualified:
        sched_results = auto_schedule_qualified_applications(db, skip_initial_sheet_sync=True)
        scheduled_cnt = sum(1 for r in sched_results if r.get("interview_id"))
        waitlisted_cnt = sum(1 for r in sched_results if not r.get("interview_id"))
    return _build_gsheet_status(
        db,
        upload_res=upload_res,
        auto_scheduled_count=scheduled_cnt,
        auto_waitlisted_count=waitlisted_cnt,
    )


@router.post("/google-sheet/push", response_model=GoogleSheetStatusResponse)
def push_to_google_sheet_endpoint(db: Session = Depends(get_db)) -> GoogleSheetStatusResponse:
    if get_active_google_sheet_config(db) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No Google Sheet link connected yet.")
    status_code, msg = push_slots_to_active_google_sheet(db)
    db.commit()
    if status_code == "ERROR":
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, msg)
    return _build_gsheet_status(db)


@router.patch("/slots/{slot_id}", response_model=InterviewerSlotItem)
def update_interviewer_slot(
    slot_id: uuid.UUID,
    payload: SlotStatusUpdateRequest,
    db: Session = Depends(get_db),
) -> InterviewerSlotItem:
    try:
        slot, _ = update_slot_status(db, slot_id, payload.status)
        db.commit()
    except ValueError as exc:
        db.rollback()
        msg = str(exc)
        code = status.HTTP_404_NOT_FOUND if "not found" in msg.lower() else status.HTTP_409_CONFLICT
        raise HTTPException(code, msg) from exc

    # If HR opened a slot back to AVAILABLE, auto-schedule any waiting PASS candidates immediately.
    if payload.status == SlotStatus.AVAILABLE:
        try:
            auto_schedule_qualified_applications(db, skip_initial_sheet_sync=True)
            db.refresh(slot)
        except Exception as exc:
            logger.warning("Auto-scheduling after slot unblock skipped: %s", exc)

    iv = db.get(Interviewer, slot.interviewer_id)
    return InterviewerSlotItem(
        slot_id=slot.id,
        interviewer_id=iv.id,
        emp_id=iv.external_emp_id,
        name=iv.name,
        email=iv.email,
        expertise_skills=list(iv.expertise_skills or []),
        slot_date=slot.slot_date,
        start_time=slot.start_time,
        end_time=slot.end_time,
        status=slot.status,
    )

