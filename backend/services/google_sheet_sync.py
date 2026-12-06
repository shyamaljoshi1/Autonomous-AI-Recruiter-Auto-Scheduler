"""Two-way Google Sheets sync for live interviewer availability & scheduling.

Supports:
1. Connecting a Google Sheet URL (`https://docs.google.com/spreadsheets/d/<id>/...`)
2. Reading availability rows via `gspread` (when GOOGLE_SERVICE_ACCOUNT_JSON is set)
   or public CSV export fallback (`export?format=csv`) when shared via link.
3. Optional LLM-assisted header/date normalization if HR's Google Sheet uses messy/free-form columns.
4. Automatic write-back to the connected Google Sheet when the AI Auto-Scheduler books
   slots or HR updates slot/interview schedules.
"""

import io
import json
import logging
import re
import threading
import time as pytime
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import PROJECT_ROOT, settings
from backend.db.models import GoogleSheetConfig
from backend.services.sheet_sync import (
    EXPORT_COLUMNS,
    REQUIRED_COLUMNS,
    SheetUploadResult,
    SheetValidationError,
    _normalize_col,
    _parse_date,
    _parse_time,
    build_availability_export_records,
    ingest_availability_dataframe,
    normalize_sheet_dataframe,
)

logger = logging.getLogger(__name__)

_SHEET_ID_RE = re.compile(r"https?://docs\.google\.com/spreadsheets/d/([a-zA-Z0-9-_]+)")
_GID_RE = re.compile(r"[?&#]gid=([0-9]+)")
_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.readonly",
]
_AUTO_SYNC_LOCK = threading.Lock()
_LAST_AUTO_SYNC_MONO: float = 0.0


class GoogleSheetSyncError(ValueError):
    pass


class _NormalizedScheduleRow(BaseModel):
    emp_id: str
    name: str
    email: str
    expertise_skills: str = ""
    date: str = Field(..., description="YYYY-MM-DD")
    start_time: str = Field(..., description="HH:MM 24-hour")
    end_time: str = Field(..., description="HH:MM 24-hour")
    status: str = "AVAILABLE"


class _NormalizedScheduleTable(BaseModel):
    rows: List[_NormalizedScheduleRow]


def parse_google_sheet_url(sheet_url: str) -> tuple[str, str | None]:
    url = (sheet_url or "").strip()
    m = _SHEET_ID_RE.search(url)
    if not m:
        raise GoogleSheetSyncError(
            "Invalid Google Sheet URL. Expected format: https://docs.google.com/spreadsheets/d/<SPREADSHEET_ID>/edit"
        )
    spreadsheet_id = m.group(1)
    gid_match = _GID_RE.search(url)
    gid = gid_match.group(1) if gid_match else None
    return spreadsheet_id, gid


def load_service_account_info() -> dict | None:
    raw = (settings.google_service_account_json or "").strip()
    if not raw:
        return None
    if raw.startswith("{"):
        return json.loads(raw)
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise GoogleSheetSyncError(f"Service account file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_service_account_email() -> str | None:
    try:
        info = load_service_account_info()
        return info.get("client_email") if info else None
    except Exception:
        return None


def _gspread_client():
    info = load_service_account_info()
    if not info:
        return None
    import gspread
    from google.oauth2.service_account import Credentials

    creds = Credentials.from_service_account_info(info, scopes=_SCOPES)
    return gspread.authorize(creds)


def _open_worksheet(spreadsheet_id: str, worksheet_name: str | None = None, gid: str | None = None):
    client = _gspread_client()
    if client is None:
        return None
    sh = client.open_by_key(spreadsheet_id)
    if worksheet_name:
        return sh.worksheet(worksheet_name)
    if gid is not None:
        try:
            gid_int = int(gid)
            for ws in sh.worksheets():
                if ws.id == gid_int:
                    return ws
        except ValueError:
            pass
    return sh.sheet1


def _llm_normalize_messy_dataframe(df: pd.DataFrame) -> pd.DataFrame | None:
    """Use the configured LLM to normalize non-standard HR schedule columns/dates if available."""
    if not settings.llm_api_key:
        return None
    provider = settings.llm_provider.lower()
    if provider not in ("gemini", "openai"):
        return None

    csv_preview = df.head(100).to_csv(index=False)
    prompt = (
        "Convert this interviewer availability spreadsheet into standardized rows with fields: "
        "emp_id, name, email, expertise_skills (comma-separated), date (YYYY-MM-DD), "
        "start_time (HH:MM 24h), end_time (HH:MM 24h), status (AVAILABLE | BOOKED | BLOCKED).\n\n"
        f"{csv_preview}"
    )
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
                    response_schema=_NormalizedScheduleTable,
                    temperature=0.0,
                ),
            )
            parsed = _NormalizedScheduleTable.model_validate_json(resp.text)
        else:
            from openai import OpenAI

            client = OpenAI(api_key=settings.llm_api_key)
            resp = client.beta.chat.completions.parse(
                model=settings.llm_model or "gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format=_NormalizedScheduleTable,
                temperature=0.0,
            )
            parsed = resp.choices[0].message.parsed
        return pd.DataFrame([r.model_dump() for r in parsed.rows])
    except Exception as exc:
        logger.warning("LLM sheet normalization fallback failed: %s", exc)
        return None


def _probe_sheets_api_error(spreadsheet_id: str) -> str | None:
    """Ask Google Sheets API directly for the detailed 403/404 JSON reason when gspread hides it."""
    try:
        info = load_service_account_info()
        if not info:
            return None
        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2.service_account import Credentials

        creds = Credentials.from_service_account_info(info, scopes=_SCOPES)
        resp = AuthorizedSession(creds).get(
            f"https://sheets.googleapis.com/v4/spreadsheets/{spreadsheet_id}?fields=properties.title",
            timeout=10,
        )
        if resp.ok:
            return None
        try:
            err = resp.json().get("error", {})
            msg = err.get("message")
            if msg:
                return f"Google API {resp.status_code}: {msg}"
        except Exception:
            pass
        return f"Google API {resp.status_code}: {resp.text[:300]}"
    except Exception:
        return None


def _format_gspread_error(exc: Exception, spreadsheet_id: str | None = None) -> str:
    sa_email = get_service_account_email() or "your service account email"
    if isinstance(exc, PermissionError):
        if spreadsheet_id:
            probed = _probe_sheets_api_error(spreadsheet_id)
            if probed:
                if "has not been used in project" in probed or "is disabled" in probed:
                    return probed
                return f"{probed} — Also make sure '{sa_email}' has Editor access on this Google Sheet."
        return (
            f"Permission denied: enable Google Sheets API in your Google Cloud project AND "
            f"share this Google Sheet as Editor with '{sa_email}'."
        )
    cls_name = type(exc).__name__
    if cls_name == "SpreadsheetNotFound":
        return f"Google Sheet not found or not shared with '{sa_email}'. Check the URL and share as Editor."
    detail = str(exc).strip()
    if not detail and hasattr(exc, "response"):
        detail = getattr(exc.response, "text", "")[:300]
    return detail or repr(exc)


def _detect_table_layout(values: list[list[str]]) -> tuple[int, int, dict[str, int], int] | None:
    """Locate (header_row_0idx, start_col_0idx, {canonical_col: col_0idx}, last_col_0idx) in raw sheet values."""
    if not values:
        return None

    best_row_idx = -1
    best_hits = 0
    for i, row in enumerate(values[:15]):
        norm_cells = {_normalize_col(c) for c in row if str(c).strip()}
        hits = sum(1 for req in REQUIRED_COLUMNS if req in norm_cells)
        if hits > best_hits:
            best_hits = hits
            best_row_idx = i

    if best_row_idx < 0 or best_hits < 3:
        return None

    header_row = values[best_row_idx]
    col_map: dict[str, int] = {}
    non_empty_indices: list[int] = []
    for col_idx, cell in enumerate(header_row):
        text_cell = str(cell).strip()
        if text_cell:
            non_empty_indices.append(col_idx)
            canon = _normalize_col(text_cell)
            if canon not in col_map:
                col_map[canon] = col_idx

    if not non_empty_indices:
        return None
    return best_row_idx, non_empty_indices[0], col_map, non_empty_indices[-1]


def _values_to_dataframe(values: list[list[str]]) -> pd.DataFrame:
    """Convert raw Google Sheet cell grid to a DataFrame, handling blank leading rows/cols and raw CSV paste."""
    non_empty_rows = [row for row in values if any(str(cell).strip() for cell in row)]
    if not non_empty_rows:
        return pd.DataFrame(columns=EXPORT_COLUMNS[:8])

    # Case 1: User pasted entire CSV lines into column A only
    if all(sum(1 for c in row if str(c).strip()) == 1 for row in non_empty_rows):
        lines = [next(str(c).strip() for c in row if str(c).strip()) for row in non_empty_rows]
        if "," in lines[0]:
            return pd.read_csv(io.StringIO("\n".join(lines)))

    # Case 2: Find the real header row (skip blank or title rows above the table)
    header_idx = 0
    best_hits = -1
    for i, row in enumerate(non_empty_rows[:10]):
        norm_cells = {_normalize_col(c) for c in row if str(c).strip()}
        hits = sum(1 for req in REQUIRED_COLUMNS if req in norm_cells)
        if hits > best_hits:
            best_hits = hits
            header_idx = i

    raw_headers = [str(c).strip() for c in non_empty_rows[header_idx]]
    data_rows = non_empty_rows[header_idx + 1 :]

    # Pad/trim rows to header length and drop columns that have an empty header & empty values
    width = max([len(raw_headers)] + [len(r) for r in data_rows])
    padded_headers = raw_headers + [""] * (width - len(raw_headers))
    padded_rows = [list(r) + [""] * (width - len(r)) for r in data_rows]

    keep_cols = [
        idx for idx, h in enumerate(padded_headers)
        if h or any(str(r[idx]).strip() for r in padded_rows)
    ]
    clean_headers = [padded_headers[idx] or f"col_{idx}" for idx in keep_cols]
    clean_rows = [[r[idx] for idx in keep_cols] for r in padded_rows]
    return pd.DataFrame(clean_rows, columns=clean_headers)


def fetch_google_sheet_dataframe(
    spreadsheet_id: str,
    *,
    worksheet_name: str | None = None,
    gid: str | None = None,
) -> pd.DataFrame:
    """Fetch rows from Google Sheets (authenticated gspread or public CSV export fallback)."""
    ws = None
    try:
        ws = _open_worksheet(spreadsheet_id, worksheet_name=worksheet_name, gid=gid)
    except Exception as exc:
        raise GoogleSheetSyncError(_format_gspread_error(exc, spreadsheet_id=spreadsheet_id)) from exc

    if ws is not None:
        values = ws.get_all_values()
        raw_df = _values_to_dataframe(values)
    else:
        export_url = f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/export?format=csv"
        if gid:
            export_url += f"&gid={gid}"
        try:
            resp = requests.get(export_url, timeout=20)
        except Exception as exc:
            raise GoogleSheetSyncError(f"Could not fetch Google Sheet: {exc}") from exc
        if resp.status_code != 200 or "<html" in resp.text[:300].lower():
            raise GoogleSheetSyncError(
                "Could not read Google Sheet. Either set the sheet sharing to 'Anyone with the link can view' "
                "or configure GOOGLE_SERVICE_ACCOUNT_JSON and share the sheet with the service account."
            )
        raw_df = pd.read_csv(io.StringIO(resp.text))

    try:
        return normalize_sheet_dataframe(raw_df, allow_empty_rows=True)
    except SheetValidationError as exc:
        llm_df = _llm_normalize_messy_dataframe(raw_df)
        if llm_df is not None:
            return normalize_sheet_dataframe(llm_df, allow_empty_rows=True)
        raise GoogleSheetSyncError(str(exc)) from exc


def get_active_google_sheet_config(db: Session) -> GoogleSheetConfig | None:
    if not hasattr(db, "scalar"):
        return None
    return db.scalar(
        select(GoogleSheetConfig)
        .where(GoogleSheetConfig.is_active.is_(True))
        .order_by(GoogleSheetConfig.updated_at.desc())
    )


def connect_google_sheet(
    db: Session,
    *,
    sheet_url: str,
    worksheet_name: str | None = None,
    sync_immediately: bool = True,
) -> tuple[GoogleSheetConfig, SheetUploadResult | None]:
    spreadsheet_id, gid = parse_google_sheet_url(sheet_url)

    # Deactivate prior configs so one active live schedule sheet is tracked.
    existing = list(db.scalars(select(GoogleSheetConfig).where(GoogleSheetConfig.is_active.is_(True))))
    for cfg in existing:
        cfg.is_active = False

    config = GoogleSheetConfig(
        sheet_url=sheet_url.strip(),
        spreadsheet_id=spreadsheet_id,
        worksheet_name=worksheet_name.strip() if worksheet_name else None,
        gid=gid,
        is_active=True,
        last_sync_status="CONNECTED",
        last_sync_message="Google Sheet linked.",
    )
    db.add(config)
    db.flush()

    upload_res = None
    if sync_immediately:
        upload_res = pull_from_active_google_sheet(db)
    return config, upload_res


def pull_from_active_google_sheet(db: Session) -> SheetUploadResult | None:
    """Pull HR's latest edits from the active Google Sheet into `interviewer_slots`."""
    config = get_active_google_sheet_config(db)
    if config is None:
        return None

    try:
        df = fetch_google_sheet_dataframe(
            config.spreadsheet_id,
            worksheet_name=config.worksheet_name,
            gid=config.gid,
        )
        if df.empty:
            config.last_synced_at = datetime.now(timezone.utc)
            config.last_sync_status = "SYNCED"
            config.last_sync_message = "Connected sheet has headers only (0 availability rows yet)."
            db.flush()
            return None

        res = ingest_availability_dataframe(db, df, push_to_google=False)
        config.last_synced_at = datetime.now(timezone.utc)
        config.last_sync_status = "SYNCED"
        config.last_sync_message = (
            f"Pulled {res.slots_upserted} slots across {res.interviewers_upserted} interviewers "
            f"(preserved {res.preserved_booked} booked)."
        )
        db.flush()
        return res
    except Exception as exc:
        if hasattr(db, "rollback"):
            db.rollback()
        refreshed = get_active_google_sheet_config(db)
        if refreshed is not None:
            refreshed.last_sync_status = "ERROR"
            refreshed.last_sync_message = str(exc)
            db.flush()
        raise


def _row_slot_key(emp_id: str, d_val, s_val, e_val) -> tuple[str, str, str, str] | None:
    eid = str(emp_id).strip()
    if not eid:
        return None
    try:
        dt = _parse_date(d_val).isoformat()
        st = _parse_time(s_val).strftime("%H:%M")
        et = _parse_time(e_val).strftime("%H:%M")
        return (eid, dt, st, et)
    except Exception:
        return None


def _write_schedule_in_place(ws, records: list[dict]) -> int:
    """Update status/assigned_interview cells in place (preserving table layout & formatting)."""
    from gspread.utils import rowcol_to_a1

    values = ws.get_all_values()
    layout = _detect_table_layout(values)

    if layout is None:
        table_values = [EXPORT_COLUMNS] + [
            [str(rec.get(col, "")) for col in EXPORT_COLUMNS] for rec in records
        ]
        ws.update(values=table_values, range_name="A1", value_input_option="RAW")
        return len(records)

    header_row_0, start_col_0, col_map, last_col_0 = layout
    batch_updates: list[dict] = []

    if "status" not in col_map:
        last_col_0 += 1
        col_map["status"] = last_col_0
        batch_updates.append({"range": rowcol_to_a1(header_row_0 + 1, last_col_0 + 1), "values": [["status"]]})
    if "assigned_interview" not in col_map:
        last_col_0 += 1
        col_map["assigned_interview"] = last_col_0
        batch_updates.append({"range": rowcol_to_a1(header_row_0 + 1, last_col_0 + 1), "values": [["assigned_interview"]]})

    status_col = col_map["status"]
    assigned_col = col_map["assigned_interview"]

    existing_rows_by_key: dict[tuple[str, str, str, str], int] = {}
    last_data_row_0 = header_row_0
    for r_idx in range(header_row_0 + 1, len(values)):
        row = values[r_idx]
        if any(str(c).strip() for c in row):
            last_data_row_0 = r_idx
        def _cell(cname: str) -> str:
            c_idx = col_map.get(cname)
            return str(row[c_idx]).strip() if c_idx is not None and c_idx < len(row) else ""

        key = _row_slot_key(_cell("emp_id"), _cell("date"), _cell("start_time"), _cell("end_time"))
        if key is not None:
            existing_rows_by_key[key] = r_idx

    updated_or_appended = 0
    append_row_0 = last_data_row_0 + 1

    for rec in records:
        rec_key = (
            str(rec.get("emp_id", "")).strip(),
            str(rec.get("date", "")).strip(),
            str(rec.get("start_time", "")).strip(),
            str(rec.get("end_time", "")).strip(),
        )
        new_status = str(rec.get("status", ""))
        new_assigned = str(rec.get("assigned_interview", ""))

        if rec_key in existing_rows_by_key:
            target_r_0 = existing_rows_by_key[rec_key]
            cur_row = values[target_r_0]
            cur_status = str(cur_row[status_col]).strip() if status_col < len(cur_row) else ""
            cur_assigned = str(cur_row[assigned_col]).strip() if assigned_col < len(cur_row) else ""
            if cur_status != new_status:
                batch_updates.append({"range": rowcol_to_a1(target_r_0 + 1, status_col + 1), "values": [[new_status]]})
            if cur_assigned != new_assigned:
                batch_updates.append({"range": rowcol_to_a1(target_r_0 + 1, assigned_col + 1), "values": [[new_assigned]]})
            updated_or_appended += 1
        else:
            # Append missing slot row cleanly aligned to the table's exact column positions
            row_width = last_col_0 - start_col_0 + 1
            new_row = [""] * row_width
            for cname, c_idx in col_map.items():
                if start_col_0 <= c_idx <= last_col_0 and cname in rec:
                    new_row[c_idx - start_col_0] = str(rec.get(cname, ""))
            start_a1 = rowcol_to_a1(append_row_0 + 1, start_col_0 + 1)
            batch_updates.append({"range": start_a1, "values": [new_row]})
            append_row_0 += 1
            updated_or_appended += 1

    if batch_updates:
        ws.batch_update(batch_updates, value_input_option="RAW")
    return updated_or_appended


def push_slots_to_active_google_sheet(
    db: Session,
    *,
    records: list[dict] | None = None,
) -> tuple[str, str]:
    """Write the current DB schedule back to the active Google Sheet in place (preserving table formatting)."""
    config = get_active_google_sheet_config(db)
    if config is None:
        return "NO_SHEET", ""

    sa_email = get_service_account_email()
    if sa_email is None:
        msg = "Read-only mode: configure GOOGLE_SERVICE_ACCOUNT_JSON to let the agent auto-update this Google Sheet."
        config.last_sync_status = "CREDENTIALS_REQUIRED"
        config.last_sync_message = msg
        db.flush()
        return "CREDENTIALS_REQUIRED", msg

    rows_data = build_availability_export_records(db) if records is None else records
    try:
        ws = _open_worksheet(
            config.spreadsheet_id,
            worksheet_name=config.worksheet_name,
            gid=config.gid,
        )
        if ws is None:
            return "CREDENTIALS_REQUIRED", "Google credentials unavailable."

        count = _write_schedule_in_place(ws, rows_data)

        msg = f"Auto-updated {count} schedule rows in Google Sheet."
        config.last_synced_at = datetime.now(timezone.utc)
        config.last_sync_status = "WRITE_OK"
        config.last_sync_message = msg
        db.flush()
        return "WRITE_OK", msg
    except Exception as exc:
        msg = _format_gspread_error(exc, spreadsheet_id=config.spreadsheet_id)
        config.last_sync_status = "ERROR"
        config.last_sync_message = msg
        db.flush()
        return "ERROR", msg


def auto_sync_and_schedule_if_due(db: Session, *, min_interval_seconds: float = 5.0) -> dict | None:
    """Thread-safe, cooldown-guarded Google Sheet pull + LLM auto-scheduling.

    Runs automatically in the background poller and on portal page loads so HR never
    has to click sync or schedule manually after connecting a Google Sheet.
    """
    global _LAST_AUTO_SYNC_MONO
    if not hasattr(db, "scalar"):
        return None
    if get_active_google_sheet_config(db) is None:
        return None

    with _AUTO_SYNC_LOCK:
        now = pytime.monotonic()
        if min_interval_seconds > 0 and (now - _LAST_AUTO_SYNC_MONO) < min_interval_seconds:
            return None
        _LAST_AUTO_SYNC_MONO = now

        upload_res = pull_from_active_google_sheet(db)
        db.commit()

        from backend.graphs.scheduling_graph import auto_schedule_qualified_applications

        sched_results = auto_schedule_qualified_applications(db, skip_initial_sheet_sync=True)
        return {
            "slots_upserted": upload_res.slots_upserted if upload_res else 0,
            "scheduled_count": sum(1 for r in sched_results if r.get("interview_id")),
            "waitlisted_count": sum(1 for r in sched_results if not r.get("interview_id")),
        }

