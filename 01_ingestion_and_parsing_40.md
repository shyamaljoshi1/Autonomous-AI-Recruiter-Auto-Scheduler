# Module 1: Ingestion, Parsing & Structured Normalization (Shyamal)

> **Scope:** Database foundation, Job Description (JD) creation & publishing, Resume upload & dataset ingestion, LLM-based structured JSON extraction, skill normalization, deterministic experience calculation, and vector embedding generation.  
> **Frontend:** Streamlit (`Landing Page`, `Recruiter JD Creation`, `Candidate Job Board & Resume Upload`)  
> **Backend:** FastAPI + **LangGraph** (`StateGraph`) + PostgreSQL (`pgvector`) + SQLAlchemy + PyMuPDF / python-docx + LLM Structured Output

---

## 1. Architecture & Responsibilities

This module owns the **entry point of all data** into the platform and guarantees that both **unstructured resumes** and **job descriptions** are transformed into a **single canonical JSON schema**, normalized for deterministic SQL queries, and embedded for semantic vector search.

![Module 1 Ingestion and Parsing Workflow](./docs/diagrams/01_ingestion_and_parsing_flow.svg)

```
[Recruiter JD Input] ──► FastAPI /jobs ──► JD Parser Node ──► Canonical JSON + Embedding ──► PostgreSQL (jobs)
[Candidate Resume]   ──► FastAPI /apply ──► LangGraph (ScreeningGraph: extract_text -> parse_resume_llm -> normalize_and_calc_exp -> generate_embedding) ──► PostgreSQL + pgvector
```

---

## 2. Database Schema (Core Foundation)

Use **PostgreSQL 15+** with the **`pgvector`** extension enabled (`CREATE EXTENSION IF NOT EXISTS vector;`).

### 2.1 `jobs` Table
```sql
CREATE TABLE jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title VARCHAR(255) NOT NULL,
    department VARCHAR(120),
    location VARCHAR(120),
    raw_description TEXT NOT NULL,
    min_experience_years NUMERIC(4, 2) NOT NULL DEFAULT 0.0,
    mandatory_skills TEXT[] NOT NULL,          -- Normalized canonical skill names
    secondary_skills TEXT[] DEFAULT '{}',
    panel_size INT NOT NULL DEFAULT 2,
    structured_json JSONB NOT NULL,            -- Canonical JD JSON
    embedding VECTOR(768),                     -- Adjust dim to embedding model (e.g. 768 or 1536)
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT', -- DRAFT | PUBLISHED | CLOSED
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_jobs_status ON jobs(status);
CREATE INDEX idx_jobs_embedding ON jobs USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

### 2.2 `candidates` Table
```sql
CREATE TABLE candidates (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    full_name VARCHAR(255) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    phone VARCHAR(50),
    location VARCHAR(120),
    resume_file_path TEXT NOT NULL,
    raw_resume_text TEXT NOT NULL,
    structured_json JSONB NOT NULL,            -- Canonical Resume JSON
    experience_years NUMERIC(4, 2) NOT NULL DEFAULT 0.0,
    normalized_skills TEXT[] NOT NULL DEFAULT '{}',
    embedding VECTOR(768),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_candidates_skills ON candidates USING GIN (normalized_skills);
CREATE INDEX idx_candidates_embedding ON candidates USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

### 2.3 `skill_aliases` Table (Canonical Skill Taxonomy)
Ensures deterministic SQL matching does not fail due to naming variations (`JS` vs `JavaScript`, `Postgres` vs `PostgreSQL`).
```sql
CREATE TABLE skill_aliases (
    alias VARCHAR(100) PRIMARY KEY,            -- Lowercased variant, e.g., 'reactjs', 'react.js'
    canonical_name VARCHAR(100) NOT NULL       -- Canonical form, e.g., 'react'
);
```

---

## 3. Unified Canonical JSON Schema

Both **Resumes** and **Job Descriptions** must conform to the same Pydantic schema before storage and matching.

```python
from pydantic import BaseModel, Field
from typing import List, Optional

class WorkExperienceItem(BaseModel):
    role: str
    company: Optional[str] = None
    start_date: Optional[str] = Field(None, description="YYYY-MM format")
    end_date: Optional[str] = Field(None, description="YYYY-MM or 'PRESENT'")
    domain: Optional[str] = None
    highlights: List[str] = Field(default_factory=list)

class EducationItem(BaseModel):
    degree: str
    field_of_study: Optional[str] = None
    institution: Optional[str] = None
    graduation_year: Optional[int] = None

class CanonicalProfile(BaseModel):
    entity_type: str = Field(..., pattern="^(resume|job_description)$")
    title_or_role: str
    location: Optional[str] = None
    total_experience_years: float = 0.0
    core_skills: List[str] = Field(default_factory=list)
    secondary_skills: List[str] = Field(default_factory=list)
    education: List[EducationItem] = Field(default_factory=list)
    experience_details: List[WorkExperienceItem] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    summary_text: str = ""
```

---

## 4. Backend Services & Implementation Details

### 4.1 Text Extraction Service (`app/services/extractor.py`)
Supports live uploads (`.pdf`, `.docx`, `.txt`) and batch ingestion from Hugging Face reference datasets (`Dhanashri-D/resume-dataset`, `LithiVR/Resumes`).
* **PDF:** Use `fitz` (`PyMuPDF`) with `page.get_text("blocks")` sorted by `(y0, x0)` to preserve multi-column reading order.
* **DOCX:** Use `python-docx` iterating through `doc.paragraphs` and `doc.tables` so skills inside tables are not lost.
* **Cleaning:** Strip null bytes, normalize whitespace, and enforce a max character/token guard before LLM calls.

### 4.2 Autonomous Resume & JD Parser Agent (`app/agents/parser_agent.py`)
* **LLM Structured Output:** Call your LLM provider (Gemini / OpenAI) with **strict JSON schema / structured output mode** (`response_schema=CanonicalProfile`).
* **Temperature:** Set `temperature=0.0` for deterministic extraction.
* **Fallback & Validation:**
  * Validate LLM output against `CanonicalProfile`.
  * If parsing fails, retry once with error feedback; if it still fails, log `PARSE_FAILED` and flag for manual review.

### 4.3 Deterministic Experience Calculator (`app/services/experience_calc.py`)
**Never trust an LLM to sum years of experience.** Instead:
1. Let the LLM extract `start_date` (`YYYY-MM`) and `end_date` (`YYYY-MM` or `PRESENT`) for each `WorkExperienceItem`.
2. Exclude internships/part-time roles if configured by the job requisition.
3. Convert each range to `(start_month_index, end_month_index)`, **merge overlapping intervals**, and sum total months divided by `12.0`:
```python
from datetime import date

def compute_experience_years(items: list[dict]) -> float:
    intervals = []
    today = date.today()
    current_idx = today.year * 12 + today.month

    for item in items:
        start = _to_month_idx(item.get("start_date"))
        end_raw = item.get("end_date")
        end = current_idx if (not end_raw or str(end_raw).upper() == "PRESENT") else _to_month_idx(end_raw)
        if start and end and end >= start:
            intervals.append((start, end))

    if not intervals:
        return 0.0

    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    total_months = sum((e - s + 1) for s, e in merged)
    return round(total_months / 12.0, 2)
```

### 4.4 Skill Normalizer (`app/services/skill_normalizer.py`)
1. Lowercase and strip punctuation from extracted skills.
2. Lookup each skill in `skill_aliases` (cached in memory / Redis).
3. Return deduplicated canonical skill list (`List[str]`).

### 4.5 Embedding Generator (`app/services/embeddings.py`)
* Construct a clean semantic representation string from `CanonicalProfile`:
  * `f"Role: {title_or_role}. Skills: {', '.join(core_skills + secondary_skills)}. Experience: {summary_text}. Projects: {'; '.join(projects)}"`
* Generate vector using `text-embedding-004` (Gemini), `text-embedding-3-small` (OpenAI), or local `sentence-transformers/all-MiniLM-L6-v2` (384-dim).
* Store vector in `jobs.embedding` or `candidates.embedding`.

### 4.6 LangGraph Nodes (Module 1 Portion of `ScreeningGraph`)
In `app/graphs/screening_graph.py`, Module 1 provides the first four nodes operating on `ScreeningState`:
1. `extract_text_node(state)` → Calls `extractor.py` to populate `state["raw_resume_text"]`.
2. `parse_resume_llm_node(state)` → Calls `parser_agent.py` with structured output; increments `state["parse_retries"]`. Conditional edge routes back to `parse_resume_llm_node` once if JSON validation fails, or to `parse_failed_node` after max retries.
3. `normalize_and_calc_exp_node(state)` → Runs `skill_normalizer.py` and `experience_calc.py` deterministically.
4. `generate_embedding_node(state)` → Calls `embeddings.py` and persists `candidates` + `applications` (`stage = 'PARSED'`), then hands off to Module 2's `sql_gatekeeper_node`.

---

## 5. FastAPI Endpoints (Module 1)

| Method | Endpoint | Description | Request / Response |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/jobs` | Create JD & parse to canonical JSON + embedding | Body: title, raw_description, min_experience, mandatory_skills, panel_size → Returns `JobResponse` |
| `PATCH` | `/api/v1/jobs/{job_id}/publish` | Publish JD so it appears in Candidate Portal | Returns updated `status: "PUBLISHED"` |
| `GET` | `/api/v1/jobs?status=PUBLISHED` | List published JDs for Candidate Portal | Returns `List[JobSummary]` |
| `POST` | `/api/v1/jobs/{job_id}/apply` | Candidate uploads resume (`multipart/form-data`) | Form: `full_name`, `email`, `file` → Triggers extraction, parsing, normalization, and creates `application` |
| `POST` | `/api/v1/datasets/seed-resumes` | Batch ingest resumes from Hugging Face dataset for testing | Body: `dataset_name`, `limit`, `job_id` |

---

## 6. Streamlit Frontend Integration (Module 1)

* **Landing Page (`app.py`):**
  * Two prominent role cards/buttons: **"Recruiter Portal"** and **"Candidate Portal"** using `st.session_state["role"]` or Streamlit multipage navigation (`pages/1_Recruiter_Portal.py`, `pages/2_Candidate_Portal.py`).
* **Recruiter JD Creation Tab:**
  * Form inputs: Job Title, Department, Location, Min Experience (numeric), Mandatory Skills (comma-separated or multiselect), Panel Size, Full JD Text.
  * **"Create & Publish JD"** button → calls `POST /api/v1/jobs` + `PATCH /api/v1/jobs/{id}/publish`.
* **Candidate Portal Tab:**
  * Calls `GET /api/v1/jobs?status=PUBLISHED` and renders job cards with requirements.
  * Candidate selects a job, enters Name + Email, uploads PDF/DOCX via `st.file_uploader`, and clicks **"Submit Application"** → calls `POST /api/v1/jobs/{id}/apply`.

