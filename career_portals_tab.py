import sqlite3
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from config import DATABASE_PATH


def initialize_database() -> None:
    """Create the local portal table if it has not been created yet."""
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS career_portals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company_name TEXT NOT NULL,
                url TEXT NOT NULL COLLATE NOCASE UNIQUE,
                added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        #connection.execute("DELETE FROM available_jobs")

def add_portal(company_name: str, url: str) -> bool:
    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO career_portals (company_name, url)
            VALUES (?, ?)
            """,
            (company_name.strip(), url.strip()),
        )
        return cursor.rowcount > 0


def get_portals() -> list[tuple[int, str, str]]:
    with sqlite3.connect(DATABASE_PATH) as connection:
        return connection.execute(
            """
            SELECT id, company_name, url
            FROM career_portals
            ORDER BY company_name COLLATE NOCASE, id
            """
        ).fetchall()


def remove_portal(portal_id: int) -> bool:
    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.execute(
            "DELETE FROM career_portals WHERE id = ?", (portal_id,)
        )
        return cursor.rowcount > 0


def validate_portal(company_name: str, url: str) -> str | None:
    if not company_name.strip():
        return "Enter a company name."

    candidate = url.strip()
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return "Enter a valid URL beginning with http:// or https://."
    return None


def render() -> None:
    st.header("Career portals")
    st.write("Add company career websites, view your saved portals, or remove them.")

    with st.form("add_portal_form", clear_on_submit=True):
        company_name = st.text_input("Company name", placeholder="Example: Acme")
        portal_url = st.text_input(
            "Career portal URL", placeholder="https://example.com/careers"
        )
        add_submitted = st.form_submit_button("Add career portal", type="primary")

    if add_submitted:
        validation_error = validate_portal(company_name, portal_url)
        if validation_error:
            st.error(validation_error)
        else:
            normalized_url = portal_url.strip()
            if "://" not in normalized_url:
                normalized_url = f"https://{normalized_url}"
            try:
                if add_portal(company_name, normalized_url):
                    st.success(f"Added {company_name.strip()}.")
                else:
                    st.warning("That career portal URL is already in the table.")
            except sqlite3.Error as exc:
                st.error(f"Could not save the career portal: {exc}")

    portals = get_portals()
    st.subheader("Saved career portals")

    if not portals:
        st.info("No career portals have been added yet.")
        return

    st.dataframe(
        pd.DataFrame(
            portals,
            columns=["ID", "Company", "Career portal URL"],
        ).drop(columns=["ID"]),
        use_container_width=True,
        hide_index=True,
    )

    portal_options = {
        f"{company} — {url}": portal_id
        for portal_id, company, url in portals
    }
    with st.form("remove_portal_form"):
        selected_portal = st.selectbox(
            "Choose a portal to remove", options=list(portal_options)
        )
        remove_submitted = st.form_submit_button("Remove selected portal")

    if remove_submitted:
        try:
            if remove_portal(portal_options[selected_portal]):
                st.success("Career portal removed.")
                st.rerun()
            else:
                st.warning("That portal was already removed.")
        except sqlite3.Error as exc:
            st.error(f"Could not remove the career portal: {exc}")
