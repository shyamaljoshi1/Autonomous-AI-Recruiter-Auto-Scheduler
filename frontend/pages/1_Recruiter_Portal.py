"""Recruiter Portal: JD creation & publishing (Module 1), applicant list.

Ranking / shortlist / interviewer-sheet tabs are owned by Module 2.
"""

import pandas as pd
import streamlit as st

from api_client import ApiError, close_job, create_job, list_applications, list_jobs, publish_job, seed_resumes

st.set_page_config(page_title="Recruiter Portal", layout="wide")
st.title("Recruiter Portal")

tab_create, tab_jobs, tab_applicants = st.tabs(["Create JD", "My Jobs", "Applicants"])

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
                ["full_name", "email", "stage", "experience_years", "normalized_skills", "gatekeeper_status", "applied_at"]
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
