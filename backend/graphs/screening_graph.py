"""LangGraph Graph 1: ScreeningGraph.

Module 1 (this file) provides the ingestion half:

    extract_text -> parse_resume_llm -(valid)-> normalize_and_calc_exp -> generate_embedding -> [Module 2]
                         |  ^                                                                   sql_gatekeeper
                         |  |(invalid, retry once with error feedback)
                         +--+
                         | (still invalid after MAX_PARSE_ATTEMPTS)
                         v
                    parse_failed -> END

Module 2 attaches `sql_gatekeeper_node` / `hybrid_matcher_node` by passing them to
`build_screening_graph(downstream=...)`. Module 3 compiles it with a PostgresSaver
checkpointer. State therefore holds only JSON-serialisable values (no file bytes).
"""

import logging
import uuid
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.agents.parser_agent import ParseError, parse_document
from backend.db.models import ApplicationStage
from backend.db.session import session_scope
from backend.services import storage
from backend.services.candidate_repo import upsert_application, upsert_candidate
from backend.services.embeddings import embed_profile
from backend.services.experience_calc import compute_experience_years
from backend.services.extractor import ExtractionError, extract_text
from backend.services.skill_normalizer import normalize_skills
from backend.config import settings
from backend.schemas.canonical import CanonicalProfile

logger = logging.getLogger(__name__)

MAX_PARSE_ATTEMPTS = 2  # first attempt + one retry with error feedback


class ScreeningState(TypedDict, total=False):
    # inputs
    job_id: str
    full_name: str
    email: str
    resume_filename: str
    resume_file_path: str
    raw_resume_text: str  # pre-filled for dataset seeding; otherwise set by extract_text_node
    exclude_internships: bool
    # parse
    parse_retries: int
    parse_error: str | None
    parse_provider: str | None
    structured_json: dict | None
    # normalize
    normalized_skills: list[str]
    experience_years: float
    # persist
    embedding_ok: bool
    candidate_id: str | None
    application_id: str | None
    stage: str
    errors: list[str]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def extract_text_node(state: ScreeningState) -> dict[str, Any]:
    if state.get("raw_resume_text"):
        return {}
    try:
        data = storage.load_resume(state["resume_file_path"])
        text = extract_text(state["resume_filename"], data, max_chars=settings.llm_max_input_chars)
        return {"raw_resume_text": text}
    except (ExtractionError, OSError) as exc:
        return {"errors": state.get("errors", []) + [f"EXTRACTION_FAILED: {exc}"]}


def parse_resume_llm_node(state: ScreeningState) -> dict[str, Any]:
    attempt = state.get("parse_retries", 0) + 1
    try:
        result = parse_document(state["raw_resume_text"], "resume", feedback=state.get("parse_error"))
        return {
            "parse_retries": attempt,
            "parse_error": None,
            "parse_provider": result.provider,
            "structured_json": result.profile.model_dump(),
        }
    except ParseError as exc:
        logger.warning("resume parse attempt %s failed: %s", attempt, exc)
        return {
            "parse_retries": attempt,
            "parse_error": str(exc)[:2000],
            "structured_json": None,
            "errors": state.get("errors", []) + [f"parse attempt {attempt}: {str(exc)[:300]}"],
        }


def normalize_and_calc_exp_node(state: ScreeningState) -> dict[str, Any]:
    profile = CanonicalProfile.model_validate(state["structured_json"])
    core = normalize_skills(profile.core_skills)
    secondary = [s for s in normalize_skills(profile.secondary_skills) if s not in core]
    years = compute_experience_years(
        [e.model_dump() for e in profile.experience_details],
        exclude_internships=state.get("exclude_internships", False),
    )
    profile.core_skills, profile.secondary_skills = core, secondary
    profile.total_experience_years = years  # deterministic value overrides anything the LLM said
    return {
        "structured_json": profile.model_dump(),
        "normalized_skills": core + secondary,
        "experience_years": years,
    }


def generate_embedding_node(state: ScreeningState) -> dict[str, Any]:
    profile = CanonicalProfile.model_validate(state["structured_json"])
    errors = list(state.get("errors", []))
    try:
        vector = embed_profile(profile)
    except Exception as exc:  # embedding outage must not lose the application
        logger.exception("embedding failed")
        vector = None
        errors.append(f"EMBEDDING_FAILED: {exc}")

    with session_scope() as db:
        candidate_id = upsert_candidate(
            db,
            full_name=state["full_name"],
            email=state["email"],
            resume_file_path=state["resume_file_path"],
            raw_resume_text=state["raw_resume_text"],
            structured_json=state["structured_json"],
            experience_years=state["experience_years"],
            normalized_skills=state["normalized_skills"],
            embedding=vector,
            location=profile.location,
        )
        application_id = upsert_application(
            db, job_id=uuid.UUID(state["job_id"]), candidate_id=candidate_id, stage=ApplicationStage.PARSED
        )
    return {
        "embedding_ok": vector is not None,
        "candidate_id": str(candidate_id),
        "application_id": str(application_id),
        "stage": ApplicationStage.PARSED,
        "errors": errors,
    }


def parse_failed_node(state: ScreeningState) -> dict[str, Any]:
    """Record the application as PARSE_FAILED so a recruiter can review it manually."""
    with session_scope() as db:
        candidate_id = upsert_candidate(
            db,
            full_name=state["full_name"],
            email=state["email"],
            resume_file_path=state["resume_file_path"],
            raw_resume_text=state.get("raw_resume_text") or "",
            structured_json={"parse_status": "PARSE_FAILED", "errors": state.get("errors", [])},
            experience_years=0.0,
            normalized_skills=[],
            embedding=None,
        )
        application_id = upsert_application(
            db, job_id=uuid.UUID(state["job_id"]), candidate_id=candidate_id, stage=ApplicationStage.PARSE_FAILED
        )
    return {
        "candidate_id": str(candidate_id),
        "application_id": str(application_id),
        "stage": ApplicationStage.PARSE_FAILED,
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def route_after_extract(state: ScreeningState) -> str:
    return "parse_resume_llm" if state.get("raw_resume_text") else "parse_failed"


def route_after_parse(state: ScreeningState) -> str:
    if state.get("structured_json"):
        return "normalize_and_calc_exp"
    if state.get("parse_retries", 0) < MAX_PARSE_ATTEMPTS:
        return "parse_resume_llm"
    return "parse_failed"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_screening_graph(downstream: list[tuple[str, Callable]] | None = None) -> StateGraph:
    """Build (uncompiled) ScreeningGraph.

    `downstream`: ordered (name, node) pairs appended after `generate_embedding`
    (Module 2: [("sql_gatekeeper", ...), ("hybrid_matcher", ...)]).
    """
    g = StateGraph(ScreeningState)
    g.add_node("extract_text", extract_text_node)
    g.add_node("parse_resume_llm", parse_resume_llm_node)
    g.add_node("normalize_and_calc_exp", normalize_and_calc_exp_node)
    g.add_node("generate_embedding", generate_embedding_node)
    g.add_node("parse_failed", parse_failed_node)

    g.add_edge(START, "extract_text")
    g.add_conditional_edges("extract_text", route_after_extract, ["parse_resume_llm", "parse_failed"])
    g.add_conditional_edges(
        "parse_resume_llm", route_after_parse, ["parse_resume_llm", "normalize_and_calc_exp", "parse_failed"]
    )
    g.add_edge("normalize_and_calc_exp", "generate_embedding")
    g.add_edge("parse_failed", END)

    prev = "generate_embedding"
    for name, node in downstream or []:
        g.add_node(name, node)
        g.add_edge(prev, name)
        prev = name
    g.add_edge(prev, END)
    return g


_compiled = None


def get_screening_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_screening_graph().compile()
    return _compiled


def run_screening(initial: ScreeningState) -> ScreeningState:
    state: ScreeningState = {"parse_retries": 0, "errors": [], "stage": ApplicationStage.APPLIED, **initial}
    return get_screening_graph().invoke(state)
