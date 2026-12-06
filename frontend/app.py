"""Streamlit landing page: `streamlit run frontend/app.py`."""

import streamlit as st

from api_client import health

st.set_page_config(page_title="AI Recruiter & Auto-Scheduler", layout="wide")

st.title("Autonomous AI Recruiter & Auto-Scheduler")
st.caption("Resume parsing, deterministic screening, hybrid ranking and interview scheduling.")

col_r, col_c = st.columns(2)
with col_r:
    with st.container(border=True):
        st.subheader("Recruiter Portal")
        st.write("Create and publish job descriptions, review applicants, and manage interview availability.")
        st.page_link("pages/1_Recruiter_Portal.py", label="Open Recruiter Portal", icon=":material/badge:")
with col_c:
    with st.container(border=True):
        st.subheader("Candidate Portal")
        st.write("Browse open roles, upload your resume (PDF / DOCX), and track your application.")
        st.page_link("pages/2_Candidate_Portal.py", label="Open Candidate Portal", icon=":material/person:")

with st.sidebar:
    st.subheader("Backend status")
    h = health()
    if not h:
        st.error("API unreachable. Start it with `uvicorn backend.main:app --port 8000`.")
    else:
        st.write(f"Database: {'connected' if h['database'] else 'down'}")
        st.write(f"pgvector: {'enabled' if h['pgvector'] else 'missing'}")
        st.write(f"Object storage: {'Neon bucket' if h['object_storage'] else 'local disk'}")
        st.write(f"Parser: {h['llm_provider']}")
        st.write(f"Embeddings: {h['embedding_provider']} ({h['embedding_model']})")
