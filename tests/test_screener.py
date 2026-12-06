"""Module 2 Stage 1 unit tests: deterministic hard-constraint screener."""

import pytest

from backend.db.models import GatekeeperStatus
from backend.services import skill_normalizer
from backend.services.screener import evaluate_hard_constraints
from backend.services.skill_taxonomy import iter_alias_rows


@pytest.fixture(autouse=True)
def _builtin_taxonomy():
    skill_normalizer.set_alias_map(dict(iter_alias_rows()))
    yield
    skill_normalizer.invalidate_cache()


def test_pass_exact_boundary_and_aliases():
    res = evaluate_hard_constraints(
        candidate_experience=3.0,
        candidate_skills=["Python", "Postgres", "K8s", "Docker"],
        required_experience=3.0,
        mandatory_skills=["python", "postgresql", "kubernetes"],
    )
    assert res.passed is True
    assert res.status == GatekeeperStatus.PASS
    assert res.missing_skills == []
    assert res.reason == "Passed all hard constraints"


def test_reject_insufficient_experience():
    res = evaluate_hard_constraints(
        candidate_experience=2.5,
        candidate_skills=["python", "fastapi", "postgresql", "docker"],
        required_experience=3.0,
        mandatory_skills=["python", "fastapi", "postgresql", "docker"],
    )
    assert res.passed is False
    assert res.status == GatekeeperStatus.REJECT
    assert "2.50 yrs < 3.00 yrs required" in res.reason
    assert res.missing_skills == []


def test_reject_missing_mandatory_skills():
    res = evaluate_hard_constraints(
        candidate_experience=5.0,
        candidate_skills=["python", "fastapi"],
        required_experience=3.0,
        mandatory_skills=["python", "fastapi", "docker", "kubernetes"],
    )
    assert res.passed is False
    assert res.status == GatekeeperStatus.REJECT
    assert res.missing_skills == ["docker", "kubernetes"]
    assert "Missing mandatory skills: docker, kubernetes" in res.reason


def test_reject_both_experience_and_skills():
    res = evaluate_hard_constraints(
        candidate_experience=1.0,
        candidate_skills=["python"],
        required_experience=4.0,
        mandatory_skills=["python", "postgresql"],
    )
    assert res.passed is False
    assert "Experience 1.00 yrs < 4.00 yrs required" in res.reason
    assert "Missing mandatory skills: postgresql" in res.reason

