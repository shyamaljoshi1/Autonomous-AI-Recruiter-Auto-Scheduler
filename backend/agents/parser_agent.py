"""Autonomous Resume & JD Parser Agent: unstructured text -> CanonicalProfile.

LLM providers use strict structured output at temperature 0.0. The `heuristic` provider
is a rule-based offline parser (taxonomy skill scan + date-range regexes) used when no
LLM_API_KEY is configured, so the pipeline still runs end to end in development.

Retries are owned by the LangGraph ScreeningGraph: on a validation failure the graph
calls `parse_document` again with `feedback` holding the previous error.
"""

import logging
import re
from dataclasses import dataclass

from pydantic import ValidationError

from backend.config import settings
from backend.schemas.canonical import CanonicalProfile, EducationItem, LLMExtraction, WorkExperienceItem
from backend.services.skill_normalizer import find_skills_in_text

logger = logging.getLogger(__name__)

_DEFAULT_LLM_MODELS = {"gemini": "gemini-3.5-flash-lite", "openai": "gpt-4o-mini"}


class ParseError(RuntimeError):
    pass


@dataclass
class ParseResult:
    profile: CanonicalProfile
    stated_min_experience_years: float | None
    provider: str


SYSTEM_PROMPT = """You are a precise information-extraction engine for a recruiting platform.
Extract the document into the given JSON schema. Rules:
- Only use facts present in the document. Never invent employers, dates, or skills.
- Dates: start_date / end_date as "YYYY-MM". If only a year is given use "YYYY-01".
  Use "PRESENT" for ongoing roles. Use null when a date is absent.
- employment_type: one of full_time, part_time, internship, contract, freelance (null if unknown).
- core_skills: concrete technical skills, tools, languages, frameworks (short names, e.g. "PostgreSQL", "React").
  For a job description, core_skills are the REQUIRED skills; secondary_skills are nice-to-have.
- Do NOT compute total experience; only extract per-role dates.
- summary_text: 2-4 neutral sentences summarising the profile or role.
- stated_min_experience_years: for job descriptions only, the minimum years explicitly required, else null.
"""


def _resolve_provider() -> str:
    provider = settings.llm_provider.lower()
    if provider in ("gemini", "openai") and not settings.llm_api_key:
        return "heuristic"
    return provider


def active_provider() -> str:
    return _resolve_provider()


def _user_prompt(text: str, entity_type: str, title_hint: str | None, feedback: str | None) -> str:
    kind = "RESUME" if entity_type == "resume" else "JOB DESCRIPTION"
    parts = [f"Document type: {kind}"]
    if title_hint:
        parts.append(f"Known title: {title_hint}")
    if feedback:
        parts.append(
            "Your previous answer failed schema validation with this error; fix it and answer again:\n" + feedback
        )
    parts.append("---- DOCUMENT START ----\n" + text + "\n---- DOCUMENT END ----")
    return "\n\n".join(parts)


def _parse_gemini(prompt: str) -> LLMExtraction:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.llm_api_key)
    resp = client.models.generate_content(
        model=settings.llm_model or _DEFAULT_LLM_MODELS["gemini"],
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=LLMExtraction,
        ),
    )
    if not resp.text:
        raise ParseError("Gemini returned an empty response")
    return LLMExtraction.model_validate_json(resp.text)


def _parse_openai(prompt: str) -> LLMExtraction:
    from openai import OpenAI

    client = OpenAI(api_key=settings.llm_api_key)
    completions = getattr(client.chat.completions, "parse", None) or client.beta.chat.completions.parse
    resp = completions(
        model=settings.llm_model or _DEFAULT_LLM_MODELS["openai"],
        temperature=0.0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        response_format=LLMExtraction,
    )
    msg = resp.choices[0].message
    if getattr(msg, "refusal", None):
        raise ParseError(f"OpenAI refused: {msg.refusal}")
    if msg.parsed is None:
        raise ParseError("OpenAI returned no parsed content")
    return msg.parsed


# ---------------------------------------------------------------------------
# Offline heuristic parser
# ---------------------------------------------------------------------------
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE = rf"(?:{_MONTH}\s*,?\s*'?\d{{4}}|\d{{1,2}}[/-]\d{{4}}|\d{{4}}[/-]\d{{1,2}}|\d{{4}})"
_END = rf"(?:{_DATE}|present|current|now|till date|to date|ongoing)"
_RANGE_RE = re.compile(rf"({_DATE})\s*(?:-|–|—|to|until|till)\s*({_END})", re.IGNORECASE)
_DEGREE_RE = re.compile(
    r"\b(b\.?\s?tech|m\.?\s?tech|b\.?\s?e\.?|m\.?\s?e\.?|b\.?\s?sc|m\.?\s?sc|bachelor|master|ph\.?\s?d|mba|bca|mca|"
    r"b\.?\s?com|diploma|associate degree)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19[5-9]\d|20\d{2})\b")
_ROLE_WORDS = re.compile(
    r"\b(engineer|developer|scientist|analyst|manager|consultant|architect|designer|intern|lead|"
    r"administrator|specialist|programmer|tester|devops|director|officer|associate)\b",
    re.IGNORECASE,
)
_MIN_EXP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:-\s*\d+\s*)?(?:years?|yrs?)", re.IGNORECASE)


def _norm_date(raw: str) -> str | None:
    s = raw.strip().lower()
    if re.fullmatch(r"present|current|now|till date|to date|ongoing", s):
        return "PRESENT"
    from backend.services.experience_calc import to_month_idx

    idx = to_month_idx(s)
    if idx is None:
        return None
    year, month = divmod(idx - 1, 12)
    return f"{year:04d}-{month + 1:02d}"


def _parse_heuristic(text: str, entity_type: str, title_hint: str | None) -> LLMExtraction:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]

    experience: list[WorkExperienceItem] = []
    for i, line in enumerate(lines):
        for m in _RANGE_RE.finditer(line):
            start, end = _norm_date(m.group(1)), _norm_date(m.group(2))
            if not start:
                continue
            role_line = line[: m.start()].strip(" |,-–—:") or (lines[i - 1] if i > 0 else "Unknown role")
            role = role_line[:150] or "Unknown role"
            etype = "internship" if re.search(r"\bintern", role, re.IGNORECASE) else None
            experience.append(WorkExperienceItem(role=role, start_date=start, end_date=end, employment_type=etype))

    education: list[EducationItem] = []
    for line in lines:
        if _DEGREE_RE.search(line) and len(line) < 250:
            years = _YEAR_RE.findall(line)
            education.append(EducationItem(degree=line[:150], graduation_year=int(years[-1]) if years else None))
            if len(education) >= 5:
                break

    title = title_hint
    if not title:
        title = next((ln[:120] for ln in lines[:20] if _ROLE_WORDS.search(ln) and len(ln) < 120), None)
    if not title and experience:
        title = experience[0].role
    title = title or "Unknown"

    stated_min = None
    if entity_type == "job_description":
        m = _MIN_EXP_RE.search(text)
        stated_min = float(m.group(1)) if m else None

    summary = re.sub(r"\s+", " ", text)[:600]
    return LLMExtraction(
        title_or_role=title,
        location=None,
        core_skills=find_skills_in_text(text),
        secondary_skills=[],
        education=education,
        experience_details=experience,
        projects=[],
        summary_text=summary,
        stated_min_experience_years=stated_min,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_document(
    text: str,
    entity_type: str,
    title_hint: str | None = None,
    feedback: str | None = None,
) -> ParseResult:
    """Parse one document. Raises ParseError on provider or schema-validation failure."""
    if entity_type not in ("resume", "job_description"):
        raise ValueError(f"bad entity_type {entity_type!r}")
    text = text[: settings.llm_max_input_chars]
    provider = _resolve_provider()

    try:
        if provider == "gemini":
            extraction = _parse_gemini(_user_prompt(text, entity_type, title_hint, feedback))
        elif provider == "openai":
            extraction = _parse_openai(_user_prompt(text, entity_type, title_hint, feedback))
        elif provider == "heuristic":
            extraction = _parse_heuristic(text, entity_type, title_hint)
        else:
            raise ParseError(f"Unknown LLM_PROVIDER '{provider}'")
        profile = extraction.to_canonical(entity_type)
    except ValidationError as exc:
        raise ParseError(f"Schema validation failed: {exc}") from exc
    except ParseError:
        raise
    except Exception as exc:  # network / quota / provider errors
        raise ParseError(f"{provider} parse failed: {type(exc).__name__}: {exc}") from exc

    if title_hint and (not profile.title_or_role or profile.title_or_role == "Unknown"):
        profile.title_or_role = title_hint
    return ParseResult(profile=profile, stated_min_experience_years=extraction.stated_min_experience_years, provider=provider)
