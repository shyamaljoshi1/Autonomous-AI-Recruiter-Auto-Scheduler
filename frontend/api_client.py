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


def health() -> dict | None:
    try:
        root = API_BASE_URL.rsplit("/api/", 1)[0]
        return requests.get(f"{root}/health", timeout=10).json()
    except Exception:
        return None
