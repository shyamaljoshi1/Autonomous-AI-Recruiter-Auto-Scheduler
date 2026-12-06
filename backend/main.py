"""FastAPI entrypoint: `uvicorn backend.main:app --reload --port 8000`."""

from contextlib import asynccontextmanager
import logging
import threading

from fastapi import FastAPI
from sqlalchemy import text

from backend.agents.parser_agent import active_provider
from backend.api.v1 import candidates, interviewers, jobs, screening
from backend.config import settings
from backend.db.session import SessionLocal, engine
from backend.services import embeddings
from backend.services.google_sheet_sync import auto_sync_and_schedule_if_due

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _google_sheet_poll_worker(stop_event: threading.Event, interval_sec: int) -> None:
    while not stop_event.wait(timeout=interval_sec):
        try:
            with SessionLocal() as db:
                res = auto_sync_and_schedule_if_due(db, min_interval_seconds=max(1.0, interval_sec - 1.0))
                if res and res.get("scheduled_count"):
                    logger.info("Background auto-sync scheduled %s interview(s).", res["scheduled_count"])
        except Exception as exc:
            logger.warning("Background Google Sheet auto-sync tick failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    stop_event = threading.Event()
    worker: threading.Thread | None = None
    interval = int(getattr(settings, "google_sheet_poll_seconds", 0) or 0)
    if interval > 0:
        worker = threading.Thread(
            target=_google_sheet_poll_worker,
            args=(stop_event, interval),
            daemon=True,
            name="google-sheet-auto-sync",
        )
        worker.start()
        logger.info("Started Google Sheet background auto-sync & LLM scheduler (every %ss).", interval)
    try:
        yield
    finally:
        stop_event.set()
        if worker is not None:
            worker.join(timeout=2.0)


app = FastAPI(title="Autonomous AI Recruiter & Auto-Scheduler", version="0.1.0", lifespan=lifespan)

API_PREFIX = "/api/v1"
app.include_router(jobs.router, prefix=API_PREFIX)
app.include_router(candidates.router, prefix=API_PREFIX)
app.include_router(screening.router, prefix=API_PREFIX)
app.include_router(interviewers.router, prefix=API_PREFIX)


@app.get("/health")
def health() -> dict:
    db_ok = True
    vector_ok = False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            vector_ok = bool(conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).scalar())
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "database": db_ok,
        "pgvector": vector_ok,
        "object_storage": settings.object_storage_enabled,
        "llm_provider": active_provider(),
        "embedding_provider": embeddings.provider_name(),
        "embedding_model": embeddings.model_name(),
    }
