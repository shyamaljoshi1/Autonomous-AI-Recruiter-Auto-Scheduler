"""Stage 1: Deterministic Relational Screening Evaluator.

Enforces job requisition hard constraints (minimum years of experience and
mandatory normalized skills) using strict relational SQL on PostgreSQL, with a
matching pure-Python evaluator for unit testing and non-Postgres dialects.
"""

import uuid
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.db.models import Application, ApplicationStage, Candidate, GatekeeperStatus, Job
from backend.services.skill_normalizer import normalize_skills


@dataclass(frozen=True)
class GatekeeperResult:
    passed: bool
    status: str
    reason: str
    missing_skills: list[str]
    candidate_experience: float
    required_experience: float


def evaluate_hard_constraints(
    *,
    candidate_experience: float,
    candidate_skills: list[str],
    required_experience: float,
    mandatory_skills: list[str],
) -> GatekeeperResult:
    """Pure deterministic comparison used both as SQL fallback and in unit tests."""
    cand_exp = float(candidate_experience or 0.0)
    req_exp = float(required_experience or 0.0)
    cand_set = set(normalize_skills(candidate_skills))
    req_list = normalize_skills(mandatory_skills)

    exp_ok = cand_exp >= req_exp
    missing = [skill for skill in req_list if skill not in cand_set]
    skills_ok = len(missing) == 0

    if exp_ok and skills_ok:
        return GatekeeperResult(
            passed=True,
            status=GatekeeperStatus.PASS,
            reason="Passed all hard constraints",
            missing_skills=[],
            candidate_experience=cand_exp,
            required_experience=req_exp,
        )

    reasons: list[str] = []
    if not exp_ok:
        reasons.append(f"Experience {cand_exp:.2f} yrs < {req_exp:.2f} yrs required")
    if not skills_ok:
        reasons.append(f"Missing mandatory skills: {', '.join(missing)}")

    return GatekeeperResult(
        passed=False,
        status=GatekeeperStatus.REJECT,
        reason="; ".join(reasons),
        missing_skills=missing,
        candidate_experience=cand_exp,
        required_experience=req_exp,
    )


_PG_GATEKEEPER_SQL = text("""
    SELECT
        c.id AS candidate_id,
        (c.experience_years >= j.min_experience_years) AS exp_ok,
        (c.normalized_skills @> j.mandatory_skills) AS skills_ok,
        ARRAY(
            SELECT UNNEST(j.mandatory_skills)
            EXCEPT
            SELECT UNNEST(c.normalized_skills)
        ) AS missing_skills,
        c.experience_years::float AS candidate_experience,
        j.min_experience_years::float AS required_experience
    FROM candidates c
    JOIN jobs j ON j.id = :job_id
    WHERE c.id = :candidate_id
""")


def evaluate_application_gatekeeper(db: Session, application_id: uuid.UUID) -> GatekeeperResult:
    """Run Stage 1 deterministic gatekeeper for an application and persist result."""
    app = db.get(Application, application_id)
    if not app:
        raise ValueError(f"Application {application_id} not found")

    dialect = db.bind.dialect.name if db.bind is not None else ""
    if dialect == "postgresql":
        row = db.execute(
            _PG_GATEKEEPER_SQL,
            {"job_id": app.job_id, "candidate_id": app.candidate_id},
        ).mappings().first()
        if not row:
            raise ValueError(f"Candidate {app.candidate_id} or Job {app.job_id} not found")

        exp_ok = bool(row["exp_ok"])
        skills_ok = bool(row["skills_ok"])
        missing = sorted(row["missing_skills"] or [])
        cand_exp = float(row["candidate_experience"] or 0.0)
        req_exp = float(row["required_experience"] or 0.0)

        if exp_ok and skills_ok:
            result = GatekeeperResult(
                passed=True,
                status=GatekeeperStatus.PASS,
                reason="Passed all hard constraints",
                missing_skills=[],
                candidate_experience=cand_exp,
                required_experience=req_exp,
            )
        else:
            reasons: list[str] = []
            if not exp_ok:
                reasons.append(f"Experience {cand_exp:.2f} yrs < {req_exp:.2f} yrs required")
            if not skills_ok:
                reasons.append(f"Missing mandatory skills: {', '.join(missing)}")
            result = GatekeeperResult(
                passed=False,
                status=GatekeeperStatus.REJECT,
                reason="; ".join(reasons),
                missing_skills=missing,
                candidate_experience=cand_exp,
                required_experience=req_exp,
            )
    else:
        cand = db.get(Candidate, app.candidate_id)
        job = db.get(Job, app.job_id)
        if not cand or not job:
            raise ValueError(f"Candidate {app.candidate_id} or Job {app.job_id} not found")
        result = evaluate_hard_constraints(
            candidate_experience=float(cand.experience_years or 0.0),
            candidate_skills=list(cand.normalized_skills or []),
            required_experience=float(job.min_experience_years or 0.0),
            mandatory_skills=list(job.mandatory_skills or []),
        )

    app.gatekeeper_status = result.status
    app.gatekeeper_reason = result.reason
    if not result.passed:
        app.embedding_score = 0.0
        app.keyword_score = 0.0
        app.final_score = 0.0
        app.stage = ApplicationStage.SCREENED

    db.flush()
    return result

