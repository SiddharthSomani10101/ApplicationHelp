import streamlit as st

from available_jobs_tab import render as render_available_jobs
from career_portals_tab import initialize_database, render as render_career_portals
from job_suitability_tab import (
    has_user_preferences,
    render as render_job_suitability,
    render_preferences_setup,
)
from saved_jobs_tab import render as render_saved_jobs


st.set_page_config(page_title="Career Portals", page_icon="💼", layout="wide")
st.title("Career Portal Job Finder")

if not has_user_preferences():
    if render_preferences_setup():
        st.rerun()
    st.stop()

initialize_database()

# Keep navigation and page configuration here; each screen lives in its own module.
selected_page = st.sidebar.radio(
    "Navigate",
    ["Career portals", "Available jobs", "Saved jobs", "Job suitability"],
)

if selected_page == "Career portals":
    render_career_portals()
elif selected_page == "Available jobs":
    render_available_jobs()
elif selected_page == "Saved jobs":
    render_saved_jobs()
else:
    render_job_suitability()
