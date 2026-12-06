"""Module 1 unit tests: skill normalizer, extractor, heuristic parser (no DB / network)."""

import io

import pytest

from backend.services import skill_normalizer
from backend.services.skill_taxonomy import iter_alias_rows


@pytest.fixture(autouse=True)
def _builtin_taxonomy():
    skill_normalizer.set_alias_map(dict(iter_alias_rows()))
    yield
    skill_normalizer.invalidate_cache()


# --- skill normalizer -------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Postgres", "postgresql"),
        ("PostgreSQL", "postgresql"),
        ("React.js", "react"),
        ("ReactJS", "react"),
        ("JS", "javascript"),
        ("k8s", "kubernetes"),
        ("C++", "c++"),
        ("C#", "c#"),
        (".NET", ".net"),
        ("Node.js", "node.js"),
        ("CI/CD", "ci/cd"),
        ("Python (advanced)", "python"),
        ("  Golang. ", "go"),
        ("Some Niche Tool", "some niche tool"),
    ],
)
def test_normalize_skill(raw, expected):
    assert skill_normalizer.normalize_skill(raw) == expected


def test_normalize_skills_dedupes_and_splits():
    out = skill_normalizer.normalize_skills(["Postgres", "postgresql", "Docker, K8s", "", "  "])
    assert out == ["postgresql", "docker", "kubernetes"]


def test_find_skills_in_text_ignores_ambiguous_words():
    text = "Built REST services in Python and FastAPI on AWS with Postgres. I like to go to the gym."
    found = skill_normalizer.find_skills_in_text(text)
    assert {"python", "fastapi", "aws", "postgresql"} <= set(found)
    assert "go" not in found


# --- extractor ----------------------------------------------------------------
def test_clean_text():
    from backend.services.extractor import clean_text

    assert clean_text("a\x00b  \t c\r\n\n\n\nd", max_chars=6) == "ab c\n\n"[:6]


def test_extract_docx_includes_tables():
    import docx

    from backend.services.extractor import extract_text

    d = docx.Document()
    d.add_paragraph("Jane Doe - Senior Backend Engineer")
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Skills"
    table.rows[0].cells[1].text = "Kubernetes, Terraform"
    buf = io.BytesIO()
    d.save(buf)
    text = extract_text("cv.docx", buf.getvalue())
    assert "Senior Backend Engineer" in text and "Kubernetes, Terraform" in text


def test_extract_pdf():
    import pymupdf

    from backend.services.extractor import extract_text

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "John Smith Data Scientist with Python and PyTorch experience")
    text = extract_text("cv.pdf", doc.tobytes())
    assert "PyTorch" in text


def test_extract_rejects_unsupported_and_empty():
    from backend.services.extractor import ExtractionError, extract_text

    with pytest.raises(ExtractionError):
        extract_text("cv.png", b"...")
    with pytest.raises(ExtractionError):
        extract_text("cv.txt", b"   ")


# --- heuristic parser -----------------------------------------------------------
RESUME = """Jane Doe
Senior Backend Engineer
Skills: Python, FastAPI, Postgres, Docker, Kubernetes
Experience
Senior Backend Engineer, Acme Corp | Jan 2021 - Present
Backend Developer, Beta Ltd | 2018-03 – 2020-12
Software Intern, Gamma | Jun 2017 to Aug 2017
Education
B.Tech in Computer Science, XYZ University, 2017
"""


def test_heuristic_resume_parse(monkeypatch):
    from backend.agents import parser_agent
    from backend.config import settings

    monkeypatch.setattr(settings, "llm_provider", "heuristic")
    res = parser_agent.parse_document(RESUME, "resume")
    p = res.profile
    assert res.provider == "heuristic"
    assert p.entity_type == "resume"
    assert p.title_or_role == "Senior Backend Engineer"
    assert {"python", "fastapi", "postgresql", "docker", "kubernetes"} <= set(p.core_skills)
    dates = [(e.start_date, e.end_date) for e in p.experience_details]
    assert ("2021-01", "PRESENT") in dates and ("2018-03", "2020-12") in dates and ("2017-06", "2017-08") in dates
    assert any(e.employment_type == "internship" for e in p.experience_details)
    assert p.education and p.education[0].graduation_year == 2017


def test_heuristic_jd_parse_extracts_min_experience(monkeypatch):
    from backend.agents import parser_agent
    from backend.config import settings

    monkeypatch.setattr(settings, "llm_provider", "heuristic")
    res = parser_agent.parse_document(
        "We need 3+ years of experience with Python and Kafka.", "job_description", title_hint="Data Engineer"
    )
    assert res.profile.title_or_role == "Data Engineer"
    assert res.stated_min_experience_years == 3.0
    assert {"python", "kafka"} <= set(res.profile.core_skills)


def test_llm_provider_without_key_falls_back(monkeypatch):
    from backend.agents import parser_agent
    from backend.config import settings

    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "llm_api_key", None)
    assert parser_agent.active_provider() == "heuristic"


def test_openai_strict_schema_accepts_extraction_model():
    """LLMExtraction must be convertible to OpenAI's strict structured-output schema."""
    from openai.lib._pydantic import to_strict_json_schema

    from backend.schemas.canonical import LLMExtraction

    schema = to_strict_json_schema(LLMExtraction)
    assert schema["additionalProperties"] is False


# --- embeddings ---------------------------------------------------------------
def test_hash_embedding_is_deterministic_and_normalised(monkeypatch):
    from backend.config import settings
    from backend.services import embeddings

    monkeypatch.setattr(settings, "embedding_provider", "hash")
    a = embeddings.embed_text("python fastapi postgres")
    b = embeddings.embed_text("python fastapi postgres")
    assert a == b and len(a) == settings.embedding_dim
    assert abs(sum(x * x for x in a) - 1.0) < 1e-6
