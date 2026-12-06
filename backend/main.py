"""FastAPI entrypoint: `uvicorn backend.main:app --reload --port 8000`."""

import logging

from fastapi import FastAPI
from sqlalchemy import text

from backend.agents.parser_agent import active_provider
from backend.api.v1 import candidates, jobs
from backend.config import settings
from backend.db.session import engine
from backend.services import embeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Autonomous AI Recruiter & Auto-Scheduler", version="0.1.0")

API_PREFIX = "/api/v1"
app.include_router(jobs.router, prefix=API_PREFIX)
app.include_router(candidates.router, prefix=API_PREFIX)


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
