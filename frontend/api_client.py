"""Thin HTTP client the Streamlit pages use to talk to the FastAPI backend."""

import os

import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1").rstrip("/")
TIMEOUT = 300  # resume parsing can take a while on first model load


class ApiError(RuntimeError):
    pass


def _handle(resp: requests.Response):
    if resp.ok:
        return resp.json()
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        detail = resp.text
    raise ApiError(f"{resp.status_code}: {detail}")


def create_job(payload: dict) -> dict:
    return _handle(requests.post(f"{API_BASE_URL}/jobs", json=payload, timeout=TIMEOUT))


def publish_job(job_id: str) -> dict:
    return _handle(requests.patch(f"{API_BASE_URL}/jobs/{job_id}/publish", timeout=30))


def close_job(job_id: str) -> dict:
    return _handle(requests.patch(f"{API_BASE_URL}/jobs/{job_id}/close", timeout=30))


def list_jobs(status: str | None = None) -> list[dict]:
    params = {"status": status} if status else None
    return _handle(requests.get(f"{API_BASE_URL}/jobs", params=params, timeout=30))


def get_job(job_id: str) -> dict:
    return _handle(requests.get(f"{API_BASE_URL}/jobs/{job_id}", timeout=30))


def list_applications(job_id: str) -> list[dict]:
    return _handle(requests.get(f"{API_BASE_URL}/jobs/{job_id}/applications", timeout=30))


def apply(job_id: str, full_name: str, email: str, filename: str, data: bytes, mime: str | None) -> dict:
    files = {"file": (filename, data, mime or "application/octet-stream")}
    form = {"full_name": full_name, "email": email}
    return _handle(requests.post(f"{API_BASE_URL}/jobs/{job_id}/apply", data=form, files=files, timeout=TIMEOUT))


def application_status(email: str) -> list[dict]:
    return _handle(requests.get(f"{API_BASE_URL}/candidates", params={"email": email}, timeout=30))


def resume_url(candidate_id: str) -> str | None:
    try:
        return _handle(requests.get(f"{API_BASE_URL}/candidates/{candidate_id}/resume-url", timeout=30))["url"]
    except ApiError:
        return None


def seed_resumes(job_id: str, dataset_name: str, limit: int) -> dict:
    payload = {"job_id": job_id, "dataset_name": dataset_name, "limit": limit}
    return _handle(requests.post(f"{API_BASE_URL}/datasets/seed-resumes", json=payload, timeout=1800))


# --- Module 2: Screening, Hybrid Ranking & Auto-Scheduler -------------------
def evaluate_job(
    job_id: str,
    weight_embedding: float | None = None,
    weight_keyword: float | None = None,
    re_evaluate: bool = False,
) -> dict:
    payload = {
        "weight_embedding": weight_embedding,
        "weight_keyword": weight_keyword,
        "re_evaluate": re_evaluate,
    }
    return _handle(requests.post(f"{API_BASE_URL}/jobs/{job_id}/evaluate", json=payload, timeout=TIMEOUT))


def get_ranked_candidates(job_id: str) -> dict:
    return _handle(requests.get(f"{API_BASE_URL}/jobs/{job_id}/candidates", timeout=30))


def shortlist_candidates(job_id: str, application_ids: list[str]) -> dict:
    payload = {"application_ids": application_ids}
    return _handle(requests.post(f"{API_BASE_URL}/jobs/{job_id}/shortlist", json=payload, timeout=TIMEOUT))


def auto_schedule_job(job_id: str) -> dict:
    return _handle(requests.post(f"{API_BASE_URL}/jobs/{job_id}/auto-schedule", timeout=TIMEOUT))


def list_interviews(job_id: str) -> dict:
    return _handle(requests.get(f"{API_BASE_URL}/jobs/{job_id}/interviews", timeout=30))


def get_google_sheet_status() -> dict:
    return _handle(requests.get(f"{API_BASE_URL}/interviewers/google-sheet", timeout=30))


def connect_google_sheet(
    sheet_url: str,
    worksheet_name: str | None = None,
    sync_immediately: bool = True,
    auto_schedule_qualified: bool = True,
) -> dict:
    payload = {
        "sheet_url": sheet_url,
        "worksheet_name": worksheet_name or None,
        "sync_immediately": sync_immediately,
        "auto_schedule_qualified": auto_schedule_qualified,
    }
    return _handle(requests.post(f"{API_BASE_URL}/interviewers/google-sheet", json=payload, timeout=TIMEOUT))


def sync_google_sheet() -> dict:
    return _handle(requests.post(f"{API_BASE_URL}/interviewers/google-sheet/sync", timeout=60))


def push_google_sheet() -> dict:
    return _handle(requests.post(f"{API_BASE_URL}/interviewers/google-sheet/push", timeout=60))


def reschedule_interview(
    job_id: str,
    interview_id: str,
    scheduled_date: str,
    start_time: str,
    end_time: str,
    meeting_link: str | None = None,
) -> dict:
    payload = {
        "scheduled_date": scheduled_date,
        "start_time": start_time,
        "end_time": end_time,
        "meeting_link": meeting_link or None,
    }
    return _handle(requests.patch(f"{API_BASE_URL}/jobs/{job_id}/interviews/{interview_id}", json=payload, timeout=30))


def cancel_interview(job_id: str, interview_id: str) -> dict:
    return _handle(requests.delete(f"{API_BASE_URL}/jobs/{job_id}/interviews/{interview_id}", timeout=30))


def health() -> dict | None:
    try:
        root = API_BASE_URL.rsplit("/api/", 1)[0]
        return requests.get(f"{root}/health", timeout=10).json()
    except Exception:
        return None
