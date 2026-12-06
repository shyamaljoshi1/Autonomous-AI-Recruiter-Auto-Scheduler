# Module 3: Automated Notifications, Pipeline Orchestration & Verification (Nishant)

> **Scope:** LangGraph `StateGraph` orchestration (`ScreeningGraph` & `SchedulingGraph`), automated email notifications (Candidate & Interview Panel) with `.ics` calendar invites, audit logging, error handling, and automated testing.  
> **Frontend:** Streamlit (`Candidate Application Status Tracker`, `Recruiter Notification & Audit Logs`)  
> **Backend:** FastAPI + **LangGraph** (`langgraph`, `PostgresSaver`) + `aiosmtplib` / SendGrid + `jinja2` + `icalendar` + `pytest`

---

## 1. Architecture & Responsibilities

This module closes the loop after an interview is booked and ensures the entire multi-agent pipeline runs reliably without blocking HTTP requests:
1. **Notification Agent / Service:** Generates personalized HTML emails + `.ics` calendar invitations and dispatches them to both the **Candidate** and every assigned **Interview Panelist**.
2. **Pipeline Orchestrator & State Machine:** Coordinates transitions across Modules 1, 2, and 3 asynchronously with idempotency and retry handling.
3. **Observability & Testing:** Provides audit logs for every agent action and automated tests covering deterministic math, SQL screening, and concurrency-safe scheduling.

---

## 2. Database Schema (Module 3 Audit Table)

### `notification_logs` Table
```sql
CREATE TABLE notification_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    interview_id UUID NOT NULL REFERENCES interviews(id) ON DELETE CASCADE,
    recipient_email VARCHAR(255) NOT NULL,
    recipient_role VARCHAR(32) NOT NULL,       -- CANDIDATE | INTERVIEWER
    subject VARCHAR(255) NOT NULL,
    status VARCHAR(20) NOT NULL,               -- SENT | FAILED
    error_message TEXT,
    sent_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_notifications_interview ON notification_logs(interview_id);
```

---

## 3. LangGraph StateGraph Orchestration

![Module 3 LangGraph Orchestration and Notifications Workflow](./docs/diagrams/03_langgraph_orchestration_and_notifications.svg)

The entire multi-agent workflow is orchestrated as **two stateful LangGraph graphs** (`ScreeningGraph` and `SchedulingGraph`), cleanly separated around the **Human-in-the-Loop (Recruiter Shortlisting)** boundary:

### 3.1 Graph 1: `ScreeningGraph` (`app/graphs/screening_graph.py`)
Triggered asynchronously via FastAPI `BackgroundTasks` when a candidate uploads a resume (`POST /jobs/{id}/apply`):
```
extract_text ──► parse_resume_llm ──(valid JSON?)──► normalize_and_calc_exp ──► generate_embedding ──► sql_gatekeeper
                      │ (retry <= 1)                                                                       │
                      ▼                                                                        ┌── PASS ───┴─── REJECT ──┐
                 parse_failed                                                                  ▼                           ▼
                                                                                        hybrid_matcher               log_rejection
```

```python
from typing import TypedDict, Optional, List
from langgraph.graph import StateGraph, END

class ScreeningState(TypedDict):
    job_id: str
    candidate_id: str
    application_id: str
    resume_file_path: str
    raw_resume_text: str
    parsed_profile: Optional[dict]
    parse_retries: int
    normalized_skills: List[str]
    experience_years: float
    gatekeeper_status: str   # PENDING | PASS | REJECT
    gatekeeper_reason: str
    final_score: float
    error: Optional[str]

def build_screening_graph():
    g = StateGraph(ScreeningState)
    g.add_node("extract_text", extract_text_node)
    g.add_node("parse_resume_llm", parse_resume_llm_node)
    g.add_node("parse_failed", parse_failed_node)
    g.add_node("normalize_and_calc_exp", normalize_and_calc_exp_node)
    g.add_node("generate_embedding", generate_embedding_node)
    g.add_node("sql_gatekeeper", sql_gatekeeper_node)
    g.add_node("hybrid_matcher", hybrid_matcher_node)
    g.add_node("log_rejection", log_rejection_node)

    g.set_entry_point("extract_text")
    g.add_edge("extract_text", "parse_resume_llm")
    g.add_conditional_edges("parse_resume_llm", route_after_parse, {
        "retry": "parse_resume_llm",
        "ok": "normalize_and_calc_exp",
        "fail": "parse_failed",
    })
    g.add_edge("normalize_and_calc_exp", "generate_embedding")
    g.add_edge("generate_embedding", "sql_gatekeeper")
    g.add_conditional_edges("sql_gatekeeper", route_after_gatekeeper, {
        "PASS": "hybrid_matcher",
        "REJECT": "log_rejection",
    })
    g.add_edge("hybrid_matcher", END)
    g.add_edge("log_rejection", END)
    g.add_edge("parse_failed", END)
    return g.compile()
```

### 3.2 Graph 2: `SchedulingGraph` (`app/graphs/scheduling_graph.py`)
Triggered when the recruiter shortlists candidates (`POST /jobs/{id}/shortlist`):
```
find_qualified_panel ──► query_common_slots ──(slot found?)──► atomic_book_and_sync_sheet ──► send_notifications ──► END
                                                    │ (no slot)
                                                    ▼
                                              mark_waitlisted ──► END
```

```python
class SchedulingState(TypedDict):
    job_id: str
    application_id: str
    candidate_id: str
    qualified_interviewer_ids: List[str]
    selected_slot: Optional[dict]
    interview_id: Optional[str]
    status: str              # SHORTLISTED | SCHEDULED | WAITLISTED | NOTIFIED
    error: Optional[str]
```

> **Optional Persistence:** Pass `checkpointer=PostgresSaver(pool)` to `.compile(checkpointer=...)` if you want full LangGraph execution history and step-by-step replay/debugging stored in PostgreSQL.

---

## 4. Automated Email & Calendar Notification Service (`app/services/notifier.py`)

### 4.1 `.ics` Calendar Invite Generation
Use Python's `icalendar` library to attach a valid `invite.ics` file so both candidates and interviewers can add the interview to Google Calendar / Outlook in one click:
* `SUMMARY`: `Technical Interview: {job_title} - {candidate_name}`
* `DTSTART` / `DTEND`: Combined `scheduled_date` + `start_time` / `end_time` (UTC or configured timezone)
* `ATTENDEE`: Candidate email + all assigned interviewer emails
* `LOCATION`: `meeting_link` (e.g., generated Google Meet / Zoom / Jitsi link)

### 4.2 Email Templates (Jinja2)
1. **Candidate Confirmation Email (`templates/candidate_confirmation.html`):**
   * Greeting with `candidate.full_name`
   * Job Position (`job.title`), Interview Date, Time & Timezone, Duration, and Meeting Link
   * Panel overview (names/roles of interviewers)
   * Attached `invite.ics`
2. **Interview Panel Brief Email (`templates/panel_brief.html`):**
   * Sent individually or to all assigned interviewers
   * Candidate Name, Email, Total Experience (`experience_years`), Matched Skills, Hybrid Score (`final_score`)
   * Concise AI-extracted candidate summary (`structured_json.summary_text` & top projects)
   * Interview Date, Time, Meeting Link, and attached `invite.ics`

### 4.3 Delivery & Retry Policy
* **Transport:** Configurable via `.env`:
  * **Local Dev / Demo:** MailHog / Papercut SMTP (`localhost:1025`) or Python `aiosmtplib` with Gmail App Password.
  * **Production:** SendGrid / Resend API.
* **Retry & Logging:** Retry up to 3 times with exponential backoff (2s, 4s, 8s) on transient SMTP errors. Record every attempt in `notification_logs` and update `interviews.notification_status` (`SENT` or `FAILED`).

---

## 5. FastAPI Endpoints (Module 3)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/applications/status?email={email}` | Candidate checks their live pipeline stage (`APPLIED` → `SCHEDULED` / `REJECTED`) & interview details |
| `GET` | `/api/v1/interviews/{interview_id}/notifications` | View email delivery status and logs for a scheduled interview |
| `POST` | `/api/v1/interviews/{interview_id}/resend-notifications` | Manual retry button if an email failed |

---

## 6. Testing & Verification Strategy (`tests/`)

| Test File | What It Verifies |
| :--- | :--- |
| `tests/test_experience_calc.py` | Overlapping job dates, `"PRESENT"` handling, internships, and zero-experience edge cases |
| `tests/test_screener.py` | Deterministic SQL `PASS`/`REJECT` accuracy for `min_experience` and `mandatory_skills` (including alias normalization) |
| `tests/test_hybrid_matcher.py` | Score bounds `[0, 1]`, weighting (`0.6 * emb + 0.4 * kw`), and ranking order |
| `tests/test_scheduler_concurrency.py` | Simulates parallel shortlisting requests to verify `FOR UPDATE SKIP LOCKED` prevents double-booking any interviewer slot |
| `tests/test_notifier.py` | Mocks SMTP, verifies `.ics` attachment validity and `notification_logs` persistence |
| `tests/test_dataset_e2e.py` | Runs 20+ sample resumes from `Dhanashri-D/resume-dataset` / `LithiVR/Resumes` end-to-end |

---

## 7. Streamlit Frontend Integration (Module 3)

* **Candidate Application Status Tab:**
  * Candidate enters their email → calls `GET /api/v1/applications/status?email=...`
  * Displays progress stepper (`Applied` → `Screened` → `Shortlisted` → `Interview Scheduled`) and confirmed interview date/time/link if scheduled.
* **Recruiter Notification & Audit Tab:**
  * Shows `notification_logs` table (`SENT` / `FAILED`) with a **"Resend Failed Emails"** button.

