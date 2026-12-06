# Autonomous AI Recruiter & Auto-Scheduler

A multi-agent recruitment automation platform orchestrated with **LangGraph** (`StateGraph`) that eliminates manual resume screening and interview coordination bottlenecks. It combines **LLM-powered unstructured parsing** with **deterministic relational screening**, **hybrid semantic + keyword ranking**, **concurrency-safe panel scheduling**, and **automated email + calendar notifications**.

---

## 1. End-to-End System Workflow

```
1. Landing Page (Streamlit)
   ├──► Recruiter Portal
   │      ├── Create & Publish Job Description (JD + Hard Constraints)
   │      └── Upload Interviewer Availability (Excel / CSV)
   └──► Candidate Portal
          └── Browse Published JDs & Upload Resume (PDF / DOCX)
                    │
                    ▼
2. Autonomous Parser Agent (LLM + Deterministic Math)
   ├── Extracts JD & Resume into a Unified Canonical JSON Schema
   ├── Normalizes Skills via Alias Taxonomy (e.g., "Postgres" -> "PostgreSQL")
   ├── Calculates Non-Overlapping Experience Years Deterministically
   └── Generates Vector Embeddings (pgvector)
                    │
                    ▼
3. Two-Stage Screening & Ranking Engine
   ├── Stage 1 (Deterministic SQL Gatekeeper): Enforces min_experience & mandatory_skills (PASS / REJECT + Audit Reason)
   └── Stage 2 (Hybrid Matcher): Scores PASS candidates using Embedding Similarity (60%) + Keyword Overlap (40%)
                    │
                    ▼
4. Recruiter Shortlisting & AI Auto-Scheduler Agent
   ├── Recruiter reviews ranked candidates & clicks Shortlist
   ├── Agent queries `interviewer_slots` (synced from HR's Excel/CSV)
   ├── Finds common available slots across panel members
   ├── Atomically locks slots (`SELECT ... FOR UPDATE SKIP LOCKED`)
   └── Regenerates updated Excel/CSV availability sheet
                    │
                    ▼
5. Automated Email & Calendar Notification Service
   ├── Candidate Email: Confirmation + Date/Time + Meeting Link + `.ics` Invite
   └── Interview Panel Email: Candidate Brief + Matched Skills + `.ics` Invite
```

---

## 2. Architecture & Development Split

The backend and architecture are divided into three modular implementation specs:

| Module | Developer | File | Core Responsibilities |
| :--- | :---: | :--- | :--- |
| **Module 1** | **Shyamal** | [01_ingestion_and_parsing_40.md](./01_ingestion_and_parsing_40.md) | PostgreSQL + `pgvector` foundation, JD creation & publishing, Resume PDF/DOCX & Hugging Face dataset ingestion, LLM Canonical JSON parser, Skill Normalizer, Deterministic Experience Calculator, Embeddings |
| **Module 2** | **Shreeval** | [02_screening_matching_and_scheduling_40.md](./02_screening_matching_and_scheduling_40.md) | Stage 1 Deterministic SQL Screener, Stage 2 Hybrid Matcher (Embedding + Keyword) & Ranking, Excel/CSV Interviewer Sheet Ingestion, AI Auto-Scheduler (`FOR UPDATE SKIP LOCKED`), Sheet Regeneration |
| **Module 3** | **Nishant** | [03_notifications_and_pipeline_orchestration_20.md](./03_notifications_and_pipeline_orchestration_20.md) | **LangGraph** `ScreeningGraph` & `SchedulingGraph` orchestration (`PostgresSaver`), Automated Email Notifications (`aiosmtplib` + Jinja2), `.ics` Calendar Invites, Audit Logs, `pytest` Verification Suite |

---

## 3. High-Level System Architecture

![System Architecture](./docs/diagrams/00_overall_architecture.svg)

```mermaid
flowchart TD
    UI["Streamlit UI (Landing, Recruiter Portal, Candidate Portal)"] -->|HTTP / REST| API["FastAPI Backend"]

    subgraph Pipeline["LangGraph Multi-Agent & Deterministic Pipeline"]
        direction TB
        subgraph G1["Graph 1: ScreeningGraph"]
            PA["Parser Node (LLM -> Canonical JSON)"]
            SC["Stage 1: SQL Hard-Constraint Screener"]
            HM["Stage 2: Hybrid Matcher (pgvector + Keywords)"]
            PA --> SC --> HM
        end
        subgraph G2["Graph 2: SchedulingGraph"]
            AS["Auto-Scheduler Node (Atomic Slot Lock)"]
            NS["Notification Node (Email + .ics)"]
            AS --> NS
        end
    end

    API --> G1
    API --> G2

    subgraph Storage["Data & Storage Layer"]
        PG["PostgreSQL + pgvector"]
        FS["File Storage (Resumes & Excel/CSV Sheets)"]
    end

    PA <--> PG
    SC <--> PG
    HM <--> PG
    AS <--> PG
    AS <--> FS
    NS --> PG
```

---

## 4. Tech Stack

* **Frontend:** Streamlit (`app.py` + multipage Recruiter & Candidate portals)
* **Backend & Orchestration:** FastAPI (Python 3.11+, Pydantic v2, Uvicorn) + **LangGraph** (`langgraph`, `StateGraph`, `PostgresSaver`)
* **Database & Vector Store:** PostgreSQL 15+ with `pgvector` extension, SQLAlchemy 2.0
* **Document & Sheet Processing:** `PyMuPDF` (`fitz`), `python-docx`, `pandas`, `openpyxl`
* **AI / LLM & Embeddings:** Gemini / OpenAI (Structured JSON Output) + `text-embedding-004` / `all-MiniLM-L6-v2`
* **Email & Calendar:** `aiosmtplib` / SendGrid, `jinja2`, `icalendar`
* **Reference Datasets:**
  * [`Dhanashri-D/resume-dataset`](https://huggingface.co/datasets/Dhanashri-D/resume-dataset)
  * [`LithiVR/Resumes`](https://huggingface.co/datasets/LithiVR/Resumes)

---

## 5. Recommended Repository Structure

```text
Autonomous-AI-Recruiter-Auto-Scheduler/
├── README.md
├── 01_ingestion_and_parsing_40.md
├── 02_screening_matching_and_scheduling_40.md
├── 03_notifications_and_pipeline_orchestration_20.md
├── requirements.txt
├── .env.example
├── backend/
│   ├── main.py                      # FastAPI entrypoint
│   ├── config.py                    # Settings & env vars
│   ├── db/
│   │   ├── session.py               # SQLAlchemy engine & session
│   │   └── models.py                # ORM models (jobs, candidates, applications, etc.)
│   ├── schemas/
│   │   └── canonical.py             # Unified CanonicalProfile & API schemas
│   ├── agents/
│   │   ├── parser_agent.py          # LLM -> Canonical JSON
│   │   └── scheduler_agent.py       # Common slot finder & atomic booking
│   ├── graphs/
│   │   ├── screening_graph.py       # LangGraph Graph 1: Extract -> Parse -> Normalize -> Screen -> Match
│   │   └── scheduling_graph.py      # LangGraph Graph 2: Panel -> Slots -> Atomic Book -> Sheet Sync -> Notify
│   ├── services/
│   │   ├── extractor.py             # PDF / DOCX / HF Dataset text extraction
│   │   ├── experience_calc.py       # Deterministic interval merge experience math
│   │   ├── skill_normalizer.py      # Alias taxonomy normalization
│   │   ├── embeddings.py            # Vector embedding generator
│   │   ├── screener.py              # Stage 1: Deterministic SQL gatekeeper
│   │   ├── matcher.py               # Stage 2: Hybrid embedding + keyword scorer
│   │   ├── sheet_sync.py            # Excel/CSV ingestion & regeneration
│   │   └── notifier.py              # Email + .ics dispatch & notification_logs
│   ├── orchestrator/
│   │   └── pipeline.py              # State machine & background task wiring
│   ├── templates/                   # Jinja2 HTML email templates
│   └── api/
│       └── v1/                      # FastAPI routers (jobs, candidates, interviewers, interviews)
├── frontend/
│   ├── app.py                       # Streamlit Landing Page (Recruiter / Candidate buttons)
│   └── pages/
│       ├── 1_Recruiter_Portal.py    # JD creation, sheet upload, ranking, shortlist, schedule
│       └── 2_Candidate_Portal.py    # Published JDs, resume upload, status tracker
├── storage/
│   ├── resumes/                     # Uploaded candidate resumes
│   └── sheets/                      # Uploaded & auto-updated interviewer Excel/CSV sheets
└── tests/                           # Pytest suite
```

---

## 6. Quick Start (Development Setup)

The database (Postgres + `pgvector`) and resume file storage run on **Neon** (project `autonomous-ai-recruiter`, branch `production`). `neon.ts` declares the services, including the private `uploads` bucket.

1. **Pull Neon credentials** (writes `DATABASE_URL`, `DATABASE_URL_UNPOOLED` and the `AWS_*` object-storage variables into `.env.local`):
   ```bash
   npm i -g neon@latest
   npm install          # @neon/config for neon.ts
   neon deploy          # applies neon.ts and pulls env vars into .env.local
   ```
2. **Python environment** (Python 3.12):
   ```bash
   py -3.12 -m venv .venv && .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Optional `.env`** (see `.env.example`): set `LLM_API_KEY` to parse with Gemini/OpenAI. With no key, the offline `heuristic` parser is used. Embeddings default to local `all-mpnet-base-v2` (768-dim; downloaded the first time it runs).
4. **Migrate & seed the skill taxonomy.** Alembic runs over the direct (unpooled) Neon connection:
   ```bash
   python -m backend.db.init_db
   ```
5. **Run FastAPI Backend:**
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
6. **Run Streamlit Frontend:**
   ```bash
   streamlit run frontend/app.py
   ```
7. **Tests:** `pytest`

> Schema changes: edit `backend/db/models.py`, then `alembic revision --autogenerate -m "..."` and `python -m backend.db.init_db`.

