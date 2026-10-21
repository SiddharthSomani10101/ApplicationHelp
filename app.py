import streamlit as st
from dotenv import load_dotenv

from available_jobs_tab import render as render_available_jobs
from career_portals_tab import initialize_database, render as render_career_portals
from saved_jobs_tab import render as render_saved_jobs


load_dotenv()

st.set_page_config(page_title="Career Portals", page_icon="💼", layout="wide")
initialize_database()
st.title("Career Portal Job Finder")

# Keep navigation and page configuration here; each screen lives in its own module.
selected_page = st.sidebar.radio(
    "Navigate",
    ["Career portals", "Available jobs", "Saved jobs"],
)

if selected_page == "Career portals":
    render_career_portals()
elif selected_page == "Available jobs":
    render_available_jobs()
else:
    render_saved_jobs()
