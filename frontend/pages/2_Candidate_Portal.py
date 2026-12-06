"""Candidate Portal: browse published JDs, apply with a resume, track status."""

import streamlit as st

from api_client import ApiError, application_status, apply, list_jobs

st.set_page_config(page_title="Candidate Portal", layout="wide")
st.title("Candidate Portal")

tab_jobs, tab_status = st.tabs(["Open Positions", "My Applications"])

with tab_jobs:
    try:
        jobs = list_jobs(status="PUBLISHED")
    except Exception as exc:
        st.error(f"Could not load jobs: {exc}")
        jobs = []

    if not jobs:
        st.info("There are no open positions right now.")

    for job in jobs:
        with st.container(border=True):
            st.markdown(f"### {job['title']}")
            st.caption(f"{job.get('department') or ''} · {job.get('location') or 'Location not specified'}")
            st.write(f"**Minimum experience:** {job['min_experience_years']} years")
            st.write(f"**Required skills:** {', '.join(job['mandatory_skills'])}")
            if job.get("secondary_skills"):
                st.write(f"**Nice to have:** {', '.join(job['secondary_skills'][:12])}")

            with st.expander("Apply for this role"):
                with st.form(f"apply-{job['id']}", clear_on_submit=True):
                    name = st.text_input("Full name *")
                    email = st.text_input("Email *")
                    resume = st.file_uploader("Resume (PDF / DOCX) *", type=["pdf", "docx"])
                    submit = st.form_submit_button("Submit Application", type="primary")
                if submit:
                    if not name.strip() or "@" not in email or resume is None:
                        st.error("Please provide your name, a valid email and a resume.")
                    else:
                        with st.spinner("Uploading and analysing your resume..."):
                            try:
                                res = apply(job["id"], name.strip(), email.strip(), resume.name, resume.getvalue(), resume.type)
                            except ApiError as exc:
                                st.error(f"Application failed: {exc}")
                            else:
                                if res["stage"] == "PARSE_FAILED":
                                    st.warning(
                                        "Your application was received, but we could not read your resume automatically. "
                                        "A recruiter will review it manually."
                                    )
                                else:
                                    st.success("Application submitted. Thank you!")
                                    st.caption(
                                        f"Detected {res['experience_years']} years of experience · "
                                        f"Skills: {', '.join(res['normalized_skills'][:15]) or '-'}"
                                    )

with tab_status:
    email = st.text_input("Enter the email you applied with")
    if email:
        try:
            rows = application_status(email)
        except ApiError as exc:
            st.error(str(exc))
            rows = []
        if not rows:
            st.info("No applications found for this email.")
        for r in rows:
            st.write(f"**{r['job_title']}** — {r['stage']} (applied {r['applied_at'][:10]})")
