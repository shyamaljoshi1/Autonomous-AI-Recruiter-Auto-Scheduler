"""Module 2 Stage 2 unit tests: hybrid embedding + keyword matcher."""

import pytest

from backend.services import skill_normalizer
from backend.services.matcher import (
    compute_cosine_similarity,
    compute_hybrid_score,
    compute_keyword_score,
)
from backend.services.skill_taxonomy import iter_alias_rows


@pytest.fixture(autouse=True)
def _builtin_taxonomy():
    skill_normalizer.set_alias_map(dict(iter_alias_rows()))
    yield
    skill_normalizer.invalidate_cache()


def test_cosine_similarity_bounds():
    assert compute_cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert compute_cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert compute_cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == 0.0
    assert compute_cosine_similarity(None, [1.0, 0.0]) == 0.0
    assert compute_cosine_similarity([1.0], [1.0, 2.0]) == 0.0


def test_keyword_score_three_buckets_and_ranking():
    jd_json = {
        "entity_type": "job_description",
        "title_or_role": "Backend Engineer",
        "core_skills": ["python", "fastapi", "postgresql"],
        "secondary_skills": ["redis", "aws"],
        "summary_text": "Build fintech payment microservices in Python and FastAPI.",
    }
    strong_cand_json = {
        "entity_type": "resume",
        "title_or_role": "Senior Backend Engineer",
        "core_skills": ["python", "fastapi", "postgresql"],
        "secondary_skills": ["redis", "aws"],
        "projects": ["Fintech payment gateway microservices using FastAPI"],
        "summary_text": "5 years building fintech payment microservices.",
    }
    weak_cand_json = {
        "entity_type": "resume",
        "title_or_role": "Software Engineer",
        "core_skills": ["python", "fastapi", "postgresql"],
        "secondary_skills": [],
        "projects": ["Blog CMS website"],
        "summary_text": "General web development.",
    }

    strong_kw = compute_keyword_score(
        candidate_skills=["python", "fastapi", "postgresql", "redis", "aws"],
        candidate_json=strong_cand_json,
        job_mandatory_skills=["python", "fastapi", "postgresql"],
        job_secondary_skills=["redis", "aws"],
        job_json=jd_json,
    )
    weak_kw = compute_keyword_score(
        candidate_skills=["python", "fastapi", "postgresql"],
        candidate_json=weak_cand_json,
        job_mandatory_skills=["python", "fastapi", "postgresql"],
        job_secondary_skills=["redis", "aws"],
        job_json=jd_json,
    )

    assert strong_kw.core_score == 1.0
    assert strong_kw.secondary_score == 1.0
    assert weak_kw.core_score == 1.0
    assert weak_kw.secondary_score == 0.0
    assert 0.0 <= weak_kw.keyword_score < strong_kw.keyword_score <= 1.0


def test_keyword_score_renormalizes_when_no_secondary_skills():
    jd_json = {
        "entity_type": "job_description",
        "title_or_role": "Python Developer",
        "core_skills": ["python"],
        "secondary_skills": [],
        "summary_text": "Python backend developer",
    }
    cand_json = {
        "entity_type": "resume",
        "title_or_role": "Python Developer",
        "core_skills": ["python"],
        "summary_text": "Python backend developer",
    }
    res = compute_keyword_score(
        candidate_skills=["python"],
        candidate_json=cand_json,
        job_mandatory_skills=["python"],
        job_secondary_skills=[],
        job_json=jd_json,
    )
    assert res.core_score == 1.0
    assert res.keyword_score > 0.85


def test_hybrid_score_weighted_sum():
    # Default 0.60 * emb + 0.40 * kw
    assert compute_hybrid_score(0.82, 0.73, weight_embedding=0.60, weight_keyword=0.40) == 0.784
    assert compute_hybrid_score(1.5, -0.2, weight_embedding=0.5, weight_keyword=0.5) == 0.5

