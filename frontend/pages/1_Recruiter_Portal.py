"""Recruiter Portal: JD creation & publishing (Module 1), applicant list.

Ranking / shortlist / interviewer-sheet tabs are owned by Module 2.
"""

import importlib

import pandas as pd
import streamlit as st

import api_client

importlib.reload(api_client)

from api_client import (
    ApiError,
    auto_schedule_job,
    cancel_interview,
    close_job,
    connect_google_sheet,
    create_job,
    get_google_sheet_status,
    get_ranked_candidates,
    list_applications,
    list_interviews,
    list_jobs,
    publish_job,
    push_google_sheet,
    reschedule_interview,
    seed_resumes,
    shortlist_candidates,
    sync_google_sheet,
)

st.set_page_config(page_title="Recruiter Portal", layout="wide")
st.title("Recruiter Portal")

tab_create, tab_jobs, tab_applicants, tab_ranking, tab_schedule = st.tabs(
    ["Create JD", "My Jobs", "Applicants", "Screening & Ranking", "Availability & Schedule"]
)

# ---------------------------------------------------------------------------
with tab_create:
    with st.form("create_jd", clear_on_submit=False):
        c1, c2, c3 = st.columns(3)
        title = c1.text_input("Job title *")
        department = c2.text_input("Department")
        location = c3.text_input("Location")
        c4, c5 = st.columns(2)
        min_exp = c4.number_input("Minimum experience (years) *", min_value=0.0, max_value=60.0, step=0.5)
        panel_size = c5.number_input("Interview panel size", min_value=1, max_value=10, value=2)
        mandatory = st.text_input("Mandatory skills * (comma-separated)", placeholder="Python, PostgreSQL, Docker")
        secondary = st.text_input("Nice-to-have skills (comma-separated)", placeholder="Kubernetes, AWS")
        raw = st.text_area("Full job description *", height=250)
        publish_now = st.checkbox("Publish immediately", value=True)
        submitted = st.form_submit_button("Create & Publish JD" if publish_now else "Create JD", type="primary")

    if submitted:
        skills = [s.strip() for s in mandatory.split(",") if s.strip()]
        errors = []
        if len(title.strip()) < 2:
            errors.append("Job title is required.")
        if not skills:
            errors.append("At least one mandatory skill is required.")
        if len(raw.strip()) < 20:
            errors.append("Job description must be at least 20 characters.")
        for e in errors:
            st.error(e)
        if not errors:
            payload = {
                "title": title.strip(),
                "department": department.strip() or None,
                "location": location.strip() or None,
                "raw_description": raw.strip(),
                "min_experience_years": float(min_exp),
                "mandatory_skills": skills,
                "secondary_skills": [s.strip() for s in secondary.split(",") if s.strip()],
                "panel_size": int(panel_size),
                "publish": publish_now,
            }
            with st.spinner("Parsing JD and generating embedding..."):
                try:
                    job = create_job(payload)
                except ApiError as exc:
                    st.error(f"Could not create job: {exc}")
                else:
                    st.success(f"Created **{job['title']}** ({job['status']}).")
                    for w in job.get("warnings", []):
                        st.warning(w)
                    st.write("Normalized mandatory skills:", ", ".join(job["mandatory_skills"]))
                    if job["secondary_skills"]:
                        st.write("Secondary skills:", ", ".join(job["secondary_skills"]))
                    with st.expander("Canonical JD JSON"):
                        st.json(job["structured_json"])

# ---------------------------------------------------------------------------
with tab_jobs:
    try:
        jobs = list_jobs()
    except Exception as exc:
        st.error(f"Could not load jobs: {exc}")
        jobs = []
    if not jobs:
        st.info("No jobs yet. Create one in the first tab.")
    for job in jobs:
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**{job['title']}** · {job.get('department') or '-'} · {job.get('location') or '-'}")
            c1.caption(
                f"Status: {job['status']} · Min exp: {job['min_experience_years']} yrs · "
                f"Mandatory: {', '.join(job['mandatory_skills'])}"
            )
            if job["status"] == "DRAFT" and c2.button("Publish", key=f"pub-{job['id']}"):
                publish_job(job["id"])
                st.rerun()
            if job["status"] == "PUBLISHED" and c2.button("Close", key=f"close-{job['id']}"):
                close_job(job["id"])
                st.rerun()

# ---------------------------------------------------------------------------
with tab_applicants:
    try:
        all_jobs = list_jobs()
    except Exception:
        all_jobs = []
    if not all_jobs:
        st.info("No jobs yet.")
    else:
        labels = {f"{j['title']} ({j['status']})": j["id"] for j in all_jobs}
        choice = st.selectbox("Job", list(labels))
        job_id = labels[choice]
        apps = list_applications(job_id)
        if apps:
            df = pd.DataFrame(apps)[
                [
                    "full_name",
                    "email",
                    "stage",
                    "gatekeeper_status",
                    "embedding_score",
                    "keyword_score",
                    "final_score",
                    "experience_years",
                    "normalized_skills",
                    "applied_at",
                ]
            ]
            df["normalized_skills"] = df["normalized_skills"].map(", ".join)
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.info("No applications yet.")

        with st.expander("Seed test applicants from a Hugging Face dataset"):
            ds = st.selectbox("Dataset", ["Dhanashri-D/resume-dataset", "LithiVR/Resumes"])
            n = st.number_input("How many", min_value=1, max_value=50, value=5)
            if st.button("Seed resumes"):
                with st.spinner("Downloading and parsing resumes..."):
                    try:
                        res = seed_resumes(job_id, ds, int(n))
                        st.success(f"Processed {res['processed']}: {res['parsed']} parsed, {res['failed']} failed.")
                    except ApiError as exc:
                        st.error(str(exc))

# ---------------------------------------------------------------------------
with tab_ranking:
    try:
        ranking_jobs = list_jobs()
    except Exception:
        ranking_jobs = []

    if not ranking_jobs:
        st.info("Create a job first to screen and rank candidates.")
    else:
        r_labels = {f"{j['title']} ({j['status']})": j["id"] for j in ranking_jobs}
        r_choice = st.selectbox("Select Job for Screening & Ranking", list(r_labels), key="rank-job-select")
        r_job_id = r_labels[r_choice]

        try:
            ranked = get_ranked_candidates(r_job_id)
        except ApiError as exc:
            st.error(str(exc))
            ranked = None

        w_emb_disp = ranked["weight_embedding"] if ranked else 0.60
        w_kw_disp = ranked["weight_keyword"] if ranked else 0.40

        st.markdown("#### Default Hybrid Scoring Weightage & Formula")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Embedding Weight (Semantic)", f"{int(round(w_emb_disp * 100))}%", f"w_emb = {w_emb_disp:.2f}")
        mc2.metric("Keyword Weight (Skills & Domain)", f"{int(round(w_kw_disp * 100))}%", f"w_kw = {w_kw_disp:.2f}")
        mc3.metric("Keyword Sub-Weights", "50% / 30% / 20%", "Core / Secondary / Domain")
        st.info(
            f"**Formula:** `Final Score = ({w_emb_disp:.2f} × Embedding Score) + ({w_kw_disp:.2f} × Keyword Score)`  \n"
            "`Keyword Score = 50% Core Skills + 30% Secondary Skills + 20% Domain/Role Keywords` "
            "*(auto-renormalized if no secondary skills are listed on the JD)*"
        )

        if ranked:
            st.caption(
                f"Hard constraints — Min experience: **{ranked['min_experience_years']} yrs** · "
                f"Mandatory skills: **{', '.join(ranked['mandatory_skills'])}**"
            )

            passed = ranked["passed_candidates"]
            rejected = ranked["rejected_candidates"]
            st.subheader(f"Qualified Candidates ({len(passed)})")
            if passed:
                pass_df = pd.DataFrame(
                    [
                        {
                            "Candidate": c["full_name"],
                            "Exp (yrs)": c["experience_years"],
                            "Embedding Score": round(c["embedding_score"], 4),
                            "Core Skills (50%)": round(c["core_skill_score"], 4),
                            "Secondary (30%)": round(c["secondary_skill_score"], 4),
                            "Domain (20%)": round(c["domain_keyword_score"], 4),
                            "Keyword Score": round(c["keyword_score"], 4),
                            f"Emb ({w_emb_disp:.2f})": round(c["weighted_embedding_part"], 4),
                            f"Kw ({w_kw_disp:.2f})": round(c["weighted_keyword_part"], 4),
                            "Final Score": round(c["final_score"], 4),
                            "Calculation": c["score_formula"],
                            "Stage": c["stage"],
                        }
                        for c in passed
                    ]
                )
                st.dataframe(pass_df, width="stretch", hide_index=True)

                st.markdown("#### Detailed Score Calculation Breakdown")
                for c in passed:
                    with st.container(border=True):
                        st.markdown(
                            f"**{c['full_name']}** ({c['email']}) — **Final Score: `{c['final_score']:.4f}` ({c['final_score']*100:.2f}%)** · Stage: `{c['stage']}`"
                        )
                        st.code(c["score_formula"], language=None)
                        b1, b2, b3, b4 = st.columns(4)
                        b1.metric("Embedding (60%)", f"{c['embedding_score']:.4f}", f"+{c['weighted_embedding_part']:.4f}")
                        b2.metric("Core Skills (50% of Kw)", f"{c['core_skill_score']:.4f}", f"{len(c['matched_mandatory_skills'])} matched")
                        b3.metric("Secondary (30% of Kw)", f"{c['secondary_skill_score']:.4f}", f"{len(c['matched_secondary_skills'])} matched")
                        b4.metric("Domain (20% of Kw)", f"{c['domain_keyword_score']:.4f}", f"Kw +{c['weighted_keyword_part']:.4f}")
                        st.caption(
                            f"Matched Mandatory: {', '.join(c['matched_mandatory_skills']) or '-'} · "
                            f"Matched Secondary: {', '.join(c['matched_secondary_skills']) or '-'}"
                        )

                schedulable = [c for c in passed if c["stage"] != "SCHEDULED"]
                if schedulable:
                    options = {
                        f"{c['full_name']} (Score: {c['final_score']:.2%}, {c['experience_years']} yrs, {c['stage']})": c["application_id"]
                        for c in schedulable
                    }
                    selected_labels = st.multiselect(
                        "Select candidates to shortlist & auto-schedule interviews",
                        list(options.keys()),
                    )
                    if st.button("Shortlist & Auto-Schedule Interviews", type="primary", disabled=not selected_labels):
                        app_ids = [options[lbl] for lbl in selected_labels]
                        with st.spinner("Finding common interviewer slots and locking schedule..."):
                            try:
                                res = shortlist_candidates(r_job_id, app_ids)
                            except ApiError as exc:
                                st.error(str(exc))
                            else:
                                st.success(
                                    f"Scheduled: {res['scheduled_count']} · Waitlisted: {res['waitlisted_count']}"
                                )
                                for item in res["results"]:
                                    if item["interview"]:
                                        iv = item["interview"]
                                        note = iv.get("agent_notes") or item.get("reason") or ""
                                        st.info(
                                            f"**{item['candidate_name']}** → {iv['scheduled_date']} "
                                            f"{iv['start_time']}–{iv['end_time']} · Panel: {', '.join(iv['interviewer_names'])}"
                                            + (f"  \n_{note}_" if note else "")
                                        )
                                    else:
                                        st.warning(f"**{item['candidate_name']}** → {item['status']} ({item.get('reason')})")
                else:
                    st.info("All qualified candidates are already scheduled.")
            else:
                st.info("No candidates have passed hard-constraint screening yet.")

            with st.expander(f"Rejected Candidates — Hard-Constraint Audit ({len(rejected)})"):
                if rejected:
                    rej_df = pd.DataFrame(
                        [
                            {
                                "Candidate": c["full_name"],
                                "Email": c["email"],
                                "Exp (yrs)": c["experience_years"],
                                "Missing Skills": ", ".join(c["missing_mandatory_skills"]),
                                "Gatekeeper Reason": c["gatekeeper_reason"],
                            }
                            for c in rejected
                        ]
                    )
                    st.dataframe(rej_df, width="stretch", hide_index=True)
                else:
                    st.write("No rejected candidates.")

# ---------------------------------------------------------------------------
with tab_schedule:
    st.subheader("Live Google Sheet Link (Two-Way Sync)")
    try:
        gs = get_google_sheet_status()
    except ApiError as exc:
        st.error(str(exc))
        gs = {"connected": False, "write_access_configured": False}

    with st.form("connect_google_sheet_form", clear_on_submit=False):
        gs_col1, gs_col2 = st.columns([3, 1])
        gs_url = gs_col1.text_input(
            "Google Sheet URL *",
            value=gs.get("sheet_url") or "",
            placeholder="https://docs.google.com/spreadsheets/d/1AbC.../edit#gid=0",
        )
        gs_tab = gs_col2.text_input("Worksheet name (optional)", value=gs.get("worksheet_name") or "")
        gs_submit = st.form_submit_button("Save & Activate Auto-Sync Google Sheet", type="primary")

    if gs_submit:
        if not gs_url.strip():
            st.error("Please paste a Google Sheet URL.")
        else:
            with st.spinner("Connecting Google Sheet and running automatic LLM Scheduler..."):
                try:
                    res_gs = connect_google_sheet(
                        gs_url.strip(),
                        worksheet_name=gs_tab.strip() or None,
                        auto_schedule_qualified=True,
                    )
                    st.success("Google Sheet connected. Automatic two-way sync & LLM scheduling are active.")
                    if res_gs.get("upload_summary"):
                        up_s = res_gs["upload_summary"]
                        st.info(
                            f"Synced {up_s['slots_upserted']} slots across {up_s['interviewers_upserted']} interviewers "
                            f"(preserved {up_s['preserved_booked']} booked)."
                        )
                    if res_gs.get("auto_scheduled_count", 0) > 0:
                        st.success(
                            f"LLM Agent automatically scheduled {res_gs['auto_scheduled_count']} interview(s) "
                            "and updated your Google Sheet!"
                        )
                    if res_gs.get("auto_waitlisted_count", 0) > 0:
                        st.warning(f"{res_gs['auto_waitlisted_count']} candidate(s) waitlisted (no common slot available).")
                    gs = res_gs
                except ApiError as exc:
                    st.error(str(exc))

    if gs.get("connected"):
        st.success(
            f"**Auto-Sync & Auto-Schedule Active** · Sheet: [{gs['spreadsheet_id']}]({gs['sheet_url']}) · "
            f"Status: `{gs.get('last_sync_status')}`"
        )
        if gs.get("last_sync_message"):
            st.caption(gs["last_sync_message"])
        if not gs.get("write_access_configured"):
            st.warning(
                "Automatic write-back to Google Sheets requires `GOOGLE_SERVICE_ACCOUNT_JSON` in `.env` "
                "(plus Editor sharing with that service account email)."
            )
        elif gs.get("service_account_email"):
            st.caption(
                f"Any Google Sheet edits or new PASS candidates sync and schedule automatically in the background "
                f"and on page load. Editor access: `{gs['service_account_email']}`"
            )

        with st.expander("Manual Sync Tools (Optional — runs automatically)", expanded=False):
            gb1, gb2 = st.columns(2)
            if gb1.button("Pull Latest Edits from Google Sheet"):
                with st.spinner("Pulling latest rows and running LLM Scheduler..."):
                    try:
                        sync_res = sync_google_sheet()
                        st.success("Pulled latest availability from Google Sheet.")
                        if sync_res.get("auto_scheduled_count", 0) > 0:
                            st.success(f"LLM Agent auto-scheduled {sync_res['auto_scheduled_count']} interview(s)!")
                        st.rerun()
                    except ApiError as exc:
                        st.error(str(exc))
            if gb2.button("Push Current Schedule to Google Sheet"):
                with st.spinner("Pushing schedule to Google Sheet..."):
                    try:
                        pushed = push_google_sheet()
                        if pushed.get("last_sync_status") == "WRITE_OK":
                            st.success(pushed.get("last_sync_message") or "Google Sheet updated.")
                        else:
                            st.warning(pushed.get("last_sync_message") or "Credentials required for write-back.")
                    except ApiError as exc:
                        st.error(str(exc))

    with st.expander("Google Sheet Required Columns & Sample Rows", expanded=False):
        st.caption(
            "Create a Google Sheet with these columns (`emp_id`, `name`, `email`, `expertise_skills`, "
            "`date`, `start_time`, `end_time`, `status`) and share it as **Editor** with your service account email."
        )
        st.code(
            "emp_id,name,email,expertise_skills,date,start_time,end_time,status\n"
            "EMP101,Priya Nair,priya@company.com,\"python,fastapi,postgresql\",2026-12-08,10:00,11:00,AVAILABLE\n"
            "EMP102,Rahul Verma,rahul@company.com,\"python,docker,kubernetes\",2026-12-08,10:00,11:00,AVAILABLE",
            language="csv",
        )

    st.divider()
    st.subheader("Scheduled Interviews, Reschedule & Waitlist")
    try:
        sched_jobs = list_jobs()
    except Exception:
        sched_jobs = []
    if sched_jobs:
        s_labels = {f"{j['title']} ({j['status']})": j["id"] for j in sched_jobs}
        s_choice = st.selectbox("Job Schedule", list(s_labels), key="sched-job-select")
        s_job_id = s_labels[s_choice]

        try:
            job_cands = get_ranked_candidates(s_job_id)
            ready_pass = [
                c for c in job_cands.get("passed_candidates", [])
                if c["stage"] in ("SCREENED", "SHORTLISTED", "WAITLISTED")
            ]
        except Exception:
            ready_pass = []

        if ready_pass:
            ac1, ac2 = st.columns([3, 1])
            ac1.info(f"**{len(ready_pass)} qualified (`PASS`) candidate(s)** ready to be scheduled by the LLM Agent.")
            if ac2.button("Auto-Schedule with LLM Agent", type="primary", key="btn-auto-sched-job"):
                with st.spinner("LLM Scheduling Agent selecting panels, locking slots, and updating Google Sheet..."):
                    try:
                        auto_res = auto_schedule_job(s_job_id)
                        st.success(
                            f"Scheduled: {auto_res['scheduled_count']} · Waitlisted: {auto_res['waitlisted_count']}"
                        )
                        st.rerun()
                    except ApiError as exc:
                        st.error(str(exc))

        try:
            iv_data = list_interviews(s_job_id)
        except ApiError as exc:
            st.error(str(exc))
            iv_data = None
        if iv_data:
            scheduled = iv_data["scheduled_interviews"]
            waitlisted = iv_data["waitlisted_candidates"]
            if scheduled:
                iv_df = pd.DataFrame(
                    [
                        {
                            "Candidate": iv["candidate_name"],
                            "Email": iv["candidate_email"],
                            "Date": iv["scheduled_date"],
                            "Time": f"{iv['start_time']} - {iv['end_time']}",
                            "Panel": ", ".join(iv["interviewer_names"]),
                            "AI Agent Reasoning": iv.get("agent_notes") or "-",
                            "Meeting Link": iv["meeting_link"],
                            "Stage": iv["stage"],
                        }
                        for iv in scheduled
                    ]
                )
                st.dataframe(iv_df, width="stretch", hide_index=True)

                with st.expander("HR Manual Update: Reschedule or Cancel an Interview (Auto-Syncs to Google Sheet)"):
                    iv_opts = {
                        f"{iv['candidate_name']} — {iv['scheduled_date']} {iv['start_time'][:5]}-{iv['end_time'][:5]}": iv
                        for iv in scheduled
                    }
                    sel_iv_lbl = st.selectbox("Select Interview", list(iv_opts), key="edit-iv-select")
                    sel_iv = iv_opts[sel_iv_lbl]
                    rc1, rc2, rc3 = st.columns(3)
                    new_date = rc1.date_input("New Date", value=pd.to_datetime(sel_iv["scheduled_date"]).date(), key="resched-date")
                    new_start = rc2.text_input("New Start Time (HH:MM)", value=sel_iv["start_time"][:5], key="resched-start")
                    new_end = rc3.text_input("New End Time (HH:MM)", value=sel_iv["end_time"][:5], key="resched-end")
                    new_link = st.text_input("Meeting Link", value=sel_iv.get("meeting_link") or "", key="resched-link")

                    ab1, ab2 = st.columns(2)
                    if ab1.button("Save Reschedule & Sync Sheet", type="primary", key="btn-resched"):
                        try:
                            reschedule_interview(
                                s_job_id,
                                sel_iv["interview_id"],
                                new_date.isoformat(),
                                new_start.strip(),
                                new_end.strip(),
                                new_link.strip() or None,
                            )
                            st.success("Interview rescheduled and sheet updated.")
                            st.rerun()
                        except ApiError as exc:
                            st.error(str(exc))
                    if ab2.button("Cancel Interview & Free Slots", type="secondary", key="btn-cancel-iv"):
                        try:
                            cancel_interview(s_job_id, sel_iv["interview_id"])
                            st.warning("Interview cancelled; panel slots restored to AVAILABLE.")
                            st.rerun()
                        except ApiError as exc:
                            st.error(str(exc))
            else:
                st.info("No interviews scheduled for this job yet.")

            if waitlisted:
                st.warning(f"Waitlisted candidates ({len(waitlisted)})")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Candidate": w["full_name"], "Score": w["final_score"], "Reason": w["gatekeeper_reason"]}
                            for w in waitlisted
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
