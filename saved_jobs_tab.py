import sqlite3

import pandas as pd
import streamlit as st

from available_jobs_tab import get_saved_jobs


def render() -> None:
    """Display the jobs stored from the latest scan."""
    st.header("Saved jobs")

    try:
        jobs = get_saved_jobs()
    except sqlite3.Error as exc:
        st.error(f"Could not load saved jobs from the database: {exc}")
        return

    if not jobs:
        st.info("No jobs have been saved yet. Scan career portals first.")
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Company": job[0],
                    "Job title": job[1],
                    "Job URL": job[6] or "",
                }
                for job in jobs
            ]
        ),
        column_config={
            "Job URL": st.column_config.LinkColumn("Job URL"),
        },
        use_container_width=True,
        hide_index=True,
    )
