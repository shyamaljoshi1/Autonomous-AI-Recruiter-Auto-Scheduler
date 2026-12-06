# Module 2: Deterministic Screening, Hybrid Matching & Auto-Scheduler (Shreeval)

> **Scope:** Stage 1 Deterministic SQL hard-constraint gatekeeper, Stage 2 Hybrid Matching (Embedding + Keyword) & candidate ranking, Excel/CSV interviewer availability ingestion, AI Auto-Scheduler agent (common slot discovery, atomic DB booking, Excel/CSV sheet regeneration).  
> **Frontend:** Streamlit (`Recruiter Candidate Ranking & Shortlist`, `Interviewer Sheet Upload`, `Interview Schedule Viewer`)  
> **Backend:** FastAPI + **LangGraph** (`StateGraph`) + PostgreSQL (`pgvector`, `SELECT ... FOR UPDATE`) + `pandas` / `openpyxl`

---

## 1. Architecture & Responsibilities

This module executes the **decision and coordination core** of the pipeline:
1. **Deterministic Gatekeeper (Stage 1):** Eliminates subjective AI bias on hard requirements using strict SQL logic.
2. **Hybrid Matcher (Stage 2):** Ranks `PASS` candidates by combining semantic embedding similarity and exact keyword/skill overlap.
3. **Auto-Scheduler Agent:** Reads interviewer availability (synced from HR's Excel/CSV sheet), finds common panel slots, atomically locks slots to prevent double-booking, and writes back the updated availability sheet.

![Module 2 Screening, Hybrid Matching and Auto-Scheduler Workflow](./docs/diagrams/02_screening_and_scheduling_flow.svg)

---

## 2. Database Schema (Module 2 Tables)

### 2.1 `applications` Table
```sql
CREATE TABLE applications (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    candidate_id UUID NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    gatekeeper_status VARCHAR(20) NOT NULL DEFAULT 'PENDING', -- PENDING | PASS | REJECT
    gatekeeper_reason TEXT,                                    -- e.g. 'Missing skills: [kubernetes]; Exp 1.5 < 3.0'
    embedding_score NUMERIC(5, 4) DEFAULT 0.0,                 -- 0.0000 to 1.0000
    keyword_score NUMERIC(5, 4) DEFAULT 0.0,                   -- 0.0000 to 1.0000
    final_score NUMERIC(5, 4) DEFAULT 0.0,                     -- Weighted hybrid score
    stage VARCHAR(32) NOT NULL DEFAULT 'APPLIED',              -- APPLIED | PARSED | SCREENED | SHORTLISTED | SCHEDULED | WAITLISTED | NOTIFIED
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(job_id, candidate_id)
);

CREATE INDEX idx_applications_ranking ON applications(job_id, gatekeeper_status, final_score DESC);
```

### 2.2 `interviewers`, `interviewer_slots` & `interviews` Tables
```sql
CREATE TABLE interviewers (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_emp_id VARCHAR(64) UNIQUE NOT NULL,
    name VARCHAR(255) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    expertise_skills TEXT[] NOT NULL DEFAULT '{}'
);

CREATE TABLE interviewer_slots (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    interviewer_id UUID NOT NULL REFERENCES interviewers(id) ON DELETE CASCADE,
    slot_date DATE NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'AVAILABLE', -- AVAILABLE | BOOKED | BLOCKED
    sheet_batch_id UUID NOT NULL,
    UNIQUE(interviewer_id, slot_date, start_time, end_time)
);

CREATE INDEX idx_slots_lookup ON interviewer_slots(slot_date, start_time, status);

CREATE TABLE interviews (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    application_id UUID UNIQUE NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
    job_id UUID NOT NULL REFERENCES jobs(id),
    candidate_id UUID NOT NULL REFERENCES candidates(id),
    interviewer_ids UUID[] NOT NULL,
    slot_ids UUID[] NOT NULL,
    scheduled_date DATE NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    meeting_link TEXT,
    notification_status VARCHAR(20) NOT NULL DEFAULT 'PENDING', -- PENDING | SENT | FAILED
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

---

## 3. Two-Stage Screening & Hybrid Matching

### 3.1 Stage 1: Deterministic Relational Screening Evaluator (`app/services/screener.py`)
Runs immediately after a candidate's resume is parsed and normalized:
* **Rule 1 (Experience):** `candidate.experience_years >= job.min_experience_years`
* **Rule 2 (Mandatory Skills):** `job.mandatory_skills <@ candidate.normalized_skills` (PostgreSQL array containment operator `@>` / `<@`).
* **SQL Evaluation Query:**
```sql
SELECT
    c.id AS candidate_id,
    (c.experience_years >= j.min_experience_years) AS exp_ok,
    (c.normalized_skills @> j.mandatory_skills) AS skills_ok,
    ARRAY(
        SELECT UNNEST(j.mandatory_skills)
        EXCEPT
        SELECT UNNEST(c.normalized_skills)
    ) AS missing_skills,
    c.experience_years,
    j.min_experience_years
FROM candidates c
JOIN jobs j ON j.id = :job_id
WHERE c.id = :candidate_id;
```
* **Outcome:**
  * If `exp_ok AND skills_ok`: set `gatekeeper_status = 'PASS'`, `gatekeeper_reason = 'Passed all hard constraints'`.
  * Otherwise: set `gatekeeper_status = 'REJECT'` and build an explicit audit string (e.g., `"Experience 1.8 yrs < 3.0 yrs required; Missing mandatory skills: docker, kubernetes"`).

### 3.2 Stage 2: Hybrid Resume-JD Matcher (`app/services/matcher.py`)
Executed for all candidates with `gatekeeper_status = 'PASS'`:

1. **Embedding-Based Score ($S_{emb}$):**
   Compute cosine similarity in PostgreSQL via `pgvector`:
   ```sql
   SELECT 1 - (c.embedding <=> j.embedding) AS embedding_score
   FROM candidates c, jobs j
   WHERE c.id = :candidate_id AND j.id = :job_id;
   ```
   Clamp to `[0.0, 1.0]`.

2. **Keyword-Based Score ($S_{kw}$):**
   Weighted overlap across three buckets from `CanonicalProfile`:
   * **Core / Mandatory Skills Match (50% of $S_{kw}$):** Exact normalized overlap ratio.
   * **Secondary / Nice-to-have Skills Match (30% of $S_{kw}$):** Overlap ratio against `job.secondary_skills`.
   * **Domain / Role / Education Keywords (20% of $S_{kw}$):** TF-IDF or token overlap between `resume.projects + experience_details` and `jd.summary_text`.

3. **Final Hybrid Score ($S_{final}$):**
   $$S_{final} = (w_{emb} \cdot S_{emb}) + (w_{kw} \cdot S_{kw})$$
   Default weights: `w_emb = 0.60`, `w_kw = 0.40` (configurable per job or via API).

---

## 4. Interviewer Availability Sheet Ingestion & Sync (`app/services/sheet_sync.py`)

### 4.1 Expected Excel/CSV Columns
HR uploads `.xlsx` or `.csv` with the following schema:
`emp_id | name | email | expertise_skills | date | start_time | end_time | status`

Example row:
`EMP101 | Priya Nair | priya@company.com | python,fastapi,postgresql | 2026-12-10 | 10:00 | 11:00 | AVAILABLE`

### 4.2 Ingestion Logic
1. Parse file with `pandas.read_excel()` or `pandas.read_csv()`.
2. Validate required columns, date format (`YYYY-MM-DD`), and time format (`HH:MM`).
3. Upsert interviewers into `interviewers` (normalizing `expertise_skills` via `skill_normalizer`).
4. Upsert slots into `interviewer_slots` with a new `sheet_batch_id` (preserving already `BOOKED` slots so re-uploading a sheet never overwrites confirmed interviews).

### 4.3 Automatic Sheet & Google Sheet Two-Way Sync (`backend/services/sheet_sync.py`, `backend/services/google_sheet_sync.py`)
* **Google Sheet Link Support:** HR can connect a live Google Sheet URL (`POST /api/v1/interviewers/google-sheet`).
  * **Pull (Read):** Reads live rows via `gspread` (when `GOOGLE_SERVICE_ACCOUNT_JSON` is configured) or via Google's CSV export URL for link-shared sheets, with optional LLM normalization fallback if headers/dates are non-standard.
  * **Push (Auto-Write-Back):** Whenever `Auto-Scheduler` books a slot—or HR updates a slot/reschedules/cancels an interview in the Recruiter Portal—`export_latest_sheet()` writes the updated schedule in-place directly back to the connected Google Sheet (`status` `AVAILABLE` → `BOOKED`, `assigned_interview` populated) without generating local sheet files.
  * **`SchedulingGraph` Integration:** `sync_google_sheet_node` runs before `find_qualified_panel_node` so any manual edits HR made directly in Google Sheets are pulled before slot selection.

---

## 5. AI Agent-Based Auto-Scheduler Engine (`app/agents/scheduler_agent.py`)

Triggered when the recruiter shortlists one or more candidates (`POST /api/v1/jobs/{job_id}/shortlist`).

### 5.1 Scheduling Algorithm (Step-by-Step)
For each shortlisted `application_id` (ordered by `final_score DESC`):
1. **Fetch Job Panel Requirements:** `panel_size` (e.g., `2` interviewers) and `mandatory_skills`.
2. **Filter Qualified Interviewers:** Select interviewers whose `expertise_skills` overlap with `job.mandatory_skills` (fallback to any available interviewer if strict overlap yields fewer than `panel_size`).
3. **Find Common Time Slots:**
   Query `interviewer_slots` where `status = 'AVAILABLE'` and `slot_date >= CURRENT_DATE`, grouped by `(slot_date, start_time, end_time)` having `COUNT(DISTINCT interviewer_id) >= panel_size`.
   * Pick the earliest available common `(slot_date, start_time, end_time)`.
4. **Atomic Reservation (Concurrency-Safe Transaction):**
   ```sql
   BEGIN;
   SELECT id, interviewer_id
   FROM interviewer_slots
   WHERE slot_date = :target_date
     AND start_time = :target_start
     AND end_time = :target_end
     AND status = 'AVAILABLE'
     AND interviewer_id = ANY(:qualified_interviewer_ids)
   ORDER BY id
   LIMIT :panel_size
   FOR UPDATE SKIP LOCKED;
   ```
   * Verify `len(locked_slots) == panel_size`. If not, rollback and try the next common slot.
   * Update locked rows: `SET status = 'BOOKED'`.
   * Insert record into `interviews`.
   * Update `applications SET stage = 'SCHEDULED'`.
   * `COMMIT;`
5. **Waitlist Fallback:** If no common slot is found across the entire availability window, set `applications.stage = 'WAITLISTED'` and record reason `"No common panel slot available"`.
6. **Sync Sheet & Trigger Email:** Call `sheet_sync.export_latest_sheet()` and enqueue Module 3's Notification Service.

### 5.2 LangGraph Nodes (Module 2 Portion of `ScreeningGraph` & `SchedulingGraph`)
* **In `ScreeningGraph` (`app/graphs/screening_graph.py`):**
  1. `sql_gatekeeper_node(state)` → Executes the deterministic SQL check (`screener.py`) and sets `state["gatekeeper_status"]` (`PASS` or `REJECT`).
  2. **Conditional Edge:** `route_after_gatekeeper(state)` → Routes `PASS` to `hybrid_matcher_node`, or `REJECT` to `log_rejection_node` (`END`).
  3. `hybrid_matcher_node(state)` → Computes $S_{emb}$, $S_{kw}$, and $S_{final}$ (`matcher.py`), updates `applications` (`stage = 'SCREENED'`), and ends `ScreeningGraph`.
* **In `SchedulingGraph` (`app/graphs/scheduling_graph.py`):**
  1. `find_qualified_panel_node(state)` → Loads `panel_size` and matching interviewers from `interviewers`.
  2. `query_common_slots_node(state)` → Finds common `AVAILABLE` slots across `panel_size` interviewers.
  3. **Conditional Edge:** `route_after_slot_search(state)` → If a common slot exists, routes to `atomic_book_and_sync_sheet_node`; otherwise routes to `mark_waitlisted_node` (`END`).
  4. `atomic_book_and_sync_sheet_node(state)` → Executes `SELECT ... FOR UPDATE SKIP LOCKED`, inserts `interviews`, updates `applications.stage = 'SCHEDULED'`, regenerates Excel/CSV sheet, and hands off to Module 3's `send_notifications_node`.

---

## 6. FastAPI Endpoints (Module 2)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/jobs/{job_id}/evaluate` | Run Stage 1 + Stage 2 for pending applications of a job |
| `GET` | `/api/v1/jobs/{job_id}/candidates` | Return ranked candidates (`PASS` sorted by `final_score DESC`, plus `REJECT` list with audit reasons) |
| `POST` | `/api/v1/interviewers/upload-sheet` | Upload Excel/CSV interviewer availability sheet |
| `GET` | `/api/v1/interviewers/download-sheet` | Download the latest updated Excel/CSV availability sheet |
| `GET` / `POST` | `/api/v1/interviewers/google-sheet` | Get status or connect & sync a live Google Sheet URL |
| `POST` | `/api/v1/interviewers/google-sheet/sync` | Pull HR's latest edits from the connected Google Sheet |
| `POST` | `/api/v1/interviewers/google-sheet/push` | Push current DB schedule back to the connected Google Sheet |
| `PATCH` | `/api/v1/interviewers/slots/{slot_id}` | HR updates an unbooked slot (`AVAILABLE` / `BLOCKED`) and syncs sheet |
| `POST` | `/api/v1/jobs/{job_id}/shortlist` | Body: `{ "application_ids": [...] }` → Marks `SHORTLISTED` and invokes Auto-Scheduler Agent |
| `GET` | `/api/v1/jobs/{job_id}/interviews` | List all scheduled interviews & waitlisted candidates |
| `PATCH` / `DELETE` | `/api/v1/jobs/{job_id}/interviews/{interview_id}` | HR reschedules or cancels an interview and auto-syncs Google Sheet |

---

## 7. Streamlit Frontend Integration (Module 2)

* **Recruiter Ranking & Shortlisting Tab:**
  * Displays a `st.dataframe` of `PASS` candidates sorted by `Final Score`, showing `Embedding Score`, `Keyword Score`, `Experience (yrs)`, and `Matched Skills`.
  * Expandable section for `REJECT` candidates showing exact `gatekeeper_reason` (full auditability).
  * Checkboxes / multiselect to pick top candidates + **"Shortlist & Auto-Schedule Interviews"** button.
* **Availability & Schedule Tab:**
  * Connect a live **Google Sheet** URL (`GET`/`POST /api/v1/interviewers/google-sheet`) with two-way auto-sync (background poller + page-load sync) and automatic LLM interview scheduling.
  * Live table of `interviews` (Candidate, Panel Members, Date, Time, Agent Notes, Status) with **Reschedule** / **Cancel** actions and **Waitlisted Candidates** view (every update automatically writes back to Google Sheets).

