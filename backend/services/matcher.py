"""Stage 2: Hybrid Resume-JD Matcher.

Combines:
1. Embedding-based semantic similarity (pgvector cosine similarity, with pure-Python fallback)
2. Keyword-based matching across three weighted buckets:
   - Core / Mandatory skills (50%)
   - Secondary / Nice-to-have skills (30%)
   - Domain / Role / Education keywords (20%)
3. Final weighted hybrid score: S_final = w_emb * S_emb + w_kw * S_kw
"""

import math
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db.models import Application, ApplicationStage, Candidate, Job
from backend.services.skill_normalizer import normalize_skills

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this",
    "to", "was", "were", "will", "with", "we", "you", "your", "our", "looking", "role",
    "position", "candidate", "experience", "years", "year", "work", "working", "team",
    "skills", "required", "preferred", "strong", "good", "must", "ability", "using",
})


@dataclass(frozen=True)
class KeywordBreakdown:
    core_score: float
    secondary_score: float
    domain_score: float
    keyword_score: float


@dataclass(frozen=True)
class MatchScoreResult:
    embedding_score: float
    keyword_score: float
    final_score: float
    breakdown: KeywordBreakdown


def clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def compute_cosine_similarity(vec_a: list[float] | None, vec_b: list[float] | None) -> float:
    """Pure-Python cosine similarity clamped to [0.0, 1.0]."""
    if vec_a is None or vec_b is None or len(vec_a) == 0 or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round(clamp_unit(dot / (norm_a * norm_b)), 4)


def _extract_domain_tokens(texts: list[str]) -> set[str]:
    tokens: set[str] = set()
    for chunk in texts:
        if not chunk:
            continue
        for tok in re.findall(r"[a-z0-9][a-z0-9+#./-]*", chunk.lower()):
            cleaned = tok.strip(".-/")
            if len(cleaned) >= 2 and cleaned not in _STOPWORDS and not cleaned.isdigit():
                tokens.add(cleaned)
    return tokens


def _profile_domain_texts(profile_json: dict | None, fallback_text: str = "") -> list[str]:
    if not isinstance(profile_json, dict):
        return [fallback_text] if fallback_text else []
    parts: list[str] = []
    if profile_json.get("title_or_role"):
        parts.append(str(profile_json["title_or_role"]))
    if profile_json.get("summary_text"):
        parts.append(str(profile_json["summary_text"]))
    for proj in profile_json.get("projects") or []:
        parts.append(str(proj))
    for exp in profile_json.get("experience_details") or []:
        if isinstance(exp, dict):
            parts.extend(str(exp.get(k) or "") for k in ("role", "domain"))
            parts.extend(str(h) for h in (exp.get("highlights") or []))
    for edu in profile_json.get("education") or []:
        if isinstance(edu, dict):
            parts.extend(str(edu.get(k) or "") for k in ("degree", "field_of_study"))
    if fallback_text:
        parts.append(fallback_text)
    return parts


def compute_keyword_score(
    *,
    candidate_skills: list[str],
    candidate_json: dict | None,
    job_mandatory_skills: list[str],
    job_secondary_skills: list[str],
    job_json: dict | None,
    job_raw_description: str = "",
) -> KeywordBreakdown:
    """Compute weighted keyword overlap across Core (50%), Secondary (30%), and Domain (20%)."""
    cand_skill_set = set(normalize_skills(candidate_skills))
    if isinstance(candidate_json, dict):
        cand_skill_set |= set(normalize_skills(candidate_json.get("core_skills") or []))
        cand_skill_set |= set(normalize_skills(candidate_json.get("secondary_skills") or []))

    job_core_list = normalize_skills(
        list(job_mandatory_skills or []) + list((job_json or {}).get("core_skills") or [])
    )
    job_sec_list = [
        s for s in normalize_skills(
            list(job_secondary_skills or []) + list((job_json or {}).get("secondary_skills") or [])
        )
        if s not in job_core_list
    ]

    cand_domain_tokens = _extract_domain_tokens(_profile_domain_texts(candidate_json)) | cand_skill_set
    job_domain_tokens = _extract_domain_tokens(
        _profile_domain_texts(job_json, fallback_text=job_raw_description)
    )

    active_buckets: list[tuple[float, float]] = []

    if job_core_list:
        core_score = sum(1 for s in job_core_list if s in cand_skill_set) / len(job_core_list)
        active_buckets.append((0.50, core_score))
    else:
        core_score = 1.0

    if job_sec_list:
        secondary_score = sum(1 for s in job_sec_list if s in cand_skill_set) / len(job_sec_list)
        active_buckets.append((0.30, secondary_score))
    else:
        secondary_score = 0.0

    if job_domain_tokens:
        overlap = len(cand_domain_tokens & job_domain_tokens)
        recall = overlap / len(job_domain_tokens)
        union = len(cand_domain_tokens | job_domain_tokens)
        jaccard = overlap / union if union else 0.0
        # Blend recall (coverage of JD terms) and Jaccard (specificity)
        domain_score = clamp_unit(0.75 * recall + 0.25 * jaccard)
        active_buckets.append((0.20, domain_score))
    else:
        domain_score = 0.0

    if not active_buckets:
        total_kw = 0.0
    else:
        total_weight = sum(w for w, _ in active_buckets)
        total_kw = sum((w / total_weight) * score for w, score in active_buckets)

    return KeywordBreakdown(
        core_score=round(clamp_unit(core_score), 4),
        secondary_score=round(clamp_unit(secondary_score), 4),
        domain_score=round(clamp_unit(domain_score), 4),
        keyword_score=round(clamp_unit(total_kw), 4),
    )


def compute_hybrid_score(
    embedding_score: float,
    keyword_score: float,
    weight_embedding: float | None = None,
    weight_keyword: float | None = None,
) -> float:
    w_emb = settings.weight_embedding if weight_embedding is None else float(weight_embedding)
    w_kw = settings.weight_keyword if weight_keyword is None else float(weight_keyword)
    total = w_emb + w_kw
    if total <= 0:
        w_emb, w_kw = 0.60, 0.40
    else:
        w_emb, w_kw = w_emb / total, w_kw / total
    final = (w_emb * clamp_unit(embedding_score)) + (w_kw * clamp_unit(keyword_score))
    return round(clamp_unit(final), 4)


_PG_COSINE_SQL = text("""
    SELECT (1 - (c.embedding <=> j.embedding))::float AS embedding_score
    FROM candidates c, jobs j
    WHERE c.id = :candidate_id
      AND j.id = :job_id
      AND c.embedding IS NOT NULL
      AND j.embedding IS NOT NULL
""")


def compute_embedding_score(db: Session, candidate: Candidate, job: Job) -> float:
    if candidate.embedding is None or job.embedding is None:
        return 0.0
    dialect = db.bind.dialect.name if db.bind is not None else ""
    if dialect == "postgresql":
        val = db.execute(
            _PG_COSINE_SQL, {"candidate_id": candidate.id, "job_id": job.id}
        ).scalar()
        if val is None:
            return 0.0
        return round(clamp_unit(float(val)), 4)
    return compute_cosine_similarity(list(candidate.embedding), list(job.embedding))


def score_application(
    db: Session,
    application_id: uuid.UUID,
    *,
    weight_embedding: float | None = None,
    weight_keyword: float | None = None,
) -> MatchScoreResult:
    """Compute Stage 2 embedding + keyword hybrid score and persist on Application."""
    app = db.get(Application, application_id)
    if not app:
        raise ValueError(f"Application {application_id} not found")
    cand = db.get(Candidate, app.candidate_id)
    job = db.get(Job, app.job_id)
    if not cand or not job:
        raise ValueError(f"Candidate {app.candidate_id} or Job {app.job_id} not found")

    emb_score = compute_embedding_score(db, cand, job)
    breakdown = compute_keyword_score(
        candidate_skills=list(cand.normalized_skills or []),
        candidate_json=cand.structured_json,
        job_mandatory_skills=list(job.mandatory_skills or []),
        job_secondary_skills=list(job.secondary_skills or []),
        job_json=job.structured_json,
        job_raw_description=job.raw_description or "",
    )
    final_score = compute_hybrid_score(
        emb_score,
        breakdown.keyword_score,
        weight_embedding=weight_embedding,
        weight_keyword=weight_keyword,
    )

    app.embedding_score = emb_score
    app.keyword_score = breakdown.keyword_score
    app.final_score = final_score
    if app.stage in (ApplicationStage.APPLIED, ApplicationStage.PARSED, ApplicationStage.SCREENED):
        app.stage = ApplicationStage.SCREENED

    db.flush()
    return MatchScoreResult(
        embedding_score=emb_score,
        keyword_score=breakdown.keyword_score,
        final_score=final_score,
        breakdown=breakdown,
    )

