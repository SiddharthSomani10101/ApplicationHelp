import hashlib
import json
import os
import sqlite3
from typing import Literal

import streamlit as st
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from openai import APIError
from pydantic import BaseModel, Field

from available_jobs_tab import get_saved_jobs
from config import (
    DATABASE_PATH,
    FEEDBACK_SYSTEM_PROMPT,
    MODEL,
    SUITABILITY_SYSTEM_PROMPT,
)


class SuitabilityEvaluation(BaseModel):
    """Structured assessment of how a job matches the user's preferences."""

    suitability: Literal["Suitable", "Not Suitable"]
    reasoning: str
    matching_criteria: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)


class PreferenceUpdate(BaseModel):
    """A free-text preference update supported by user feedback."""

    reason: str = Field(description="The user's stated reason for this change")
    preference_text: str = Field(
        description=(
            "The complete revised preference text, preserving existing preferences "
            "and incorporating only the durable change stated by the user"
        ),
    )


def get_user_preferences() -> dict:
    initialize_preferences_table()
    with sqlite3.connect(DATABASE_PATH) as connection:
        row = connection.execute(
            "SELECT preference_text FROM user_preferences WHERE id = 1"
        ).fetchone()
    if row is None:
        raise RuntimeError("User preferences have not been saved.")
    return {"preference_text": row[0]}


def has_user_preferences() -> bool:
    initialize_preferences_table()
    with sqlite3.connect(DATABASE_PATH) as connection:
        return (
            connection.execute(
                "SELECT 1 FROM user_preferences WHERE id = 1"
            ).fetchone()
            is not None
        )


def initialize_preferences_table() -> None:
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_preferences (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                preference_text TEXT NOT NULL
            )
            """
        )


def save_user_preferences(preference_text: str) -> None:
    initialize_preferences_table()
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            INSERT INTO user_preferences (id, preference_text)
            VALUES (1, ?)
            ON CONFLICT(id) DO UPDATE SET preference_text = excluded.preference_text
            """,
            (preference_text,),
        )


def render_preferences_setup() -> bool:
    """Ask for preferences before allowing access to the app pages."""
    st.header("Set up your job preferences")
    st.write(
        "Your preferences are saved on this device and used to evaluate saved "
        "job postings."
    )

    with st.form("user_preferences_form"):
        preference_text = st.text_area(
            "Describe your job preferences",
            placeholder=(
                "For example: I am interested in Quantitative Analyst, Data "
                "Scientist, or AI Engineer roles. I prefer 2–3 years of relevant "
                "experience and require fewer than 7 years of total experience. "
                "I prefer remote roles in India or onsite roles in Ahmedabad."
            ),
            height=180,
        )
        submitted = st.form_submit_button("Save preferences", type="primary")

    if not submitted:
        return False
    if not preference_text.strip():
        st.error("Enter your job preferences before continuing.")
        return False

    save_user_preferences(preference_text.strip())
    return True


def apply_preference_updates(
    preference_text: str,
    reason: str,
) -> tuple[str, bool]:
    if not reason.strip():
        raise ValueError("A reason is required to update preferences.")
    if not preference_text.strip():
        raise ValueError("The revised preference text cannot be empty.")

    current_preferences = get_user_preferences()
    revised_text = preference_text.strip()
    if current_preferences.get("preference_text") == revised_text:
        return "Preferences already contain these values; no changes were made.", False

    save_user_preferences(revised_text)
    return f"Updated your job preferences. Reason: {reason}", True


def create_evaluation_agent():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY in your .env file to evaluate jobs.")

    return create_agent(
        model=ChatOpenAI(
            model=MODEL,
            api_key=api_key,
            use_responses_api=True,
        ),
        tools=[],
        system_prompt=SUITABILITY_SYSTEM_PROMPT,
        response_format=SuitabilityEvaluation,
    )


def create_feedback_agent(updated_preferences: dict[str, bool]):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY in your .env file to process feedback.")

    @tool(args_schema=PreferenceUpdate)
    def update_user_preferences(
        reason: str,
        preference_text: str,
    ) -> str:
        """Replace preference text only for a durable user-stated preference change."""
        result, changed = apply_preference_updates(preference_text, reason)
        updated_preferences["value"] = changed
        return result

    return create_agent(
        model=ChatOpenAI(
            model=MODEL,
            api_key=api_key,
            use_responses_api=True,
        ),
        tools=[update_user_preferences],
        system_prompt=FEEDBACK_SYSTEM_PROMPT,
    )


def _job_key(job: tuple) -> str:
    identity = f"{job[0]}|{job[1]}|{job[6] or job[7]}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def _evaluation_key(job: tuple, preferences: dict) -> str:
    preference_json = json.dumps(preferences, sort_keys=True)
    return f"{_job_key(job)}:{hashlib.sha256(preference_json.encode()).hexdigest()}"


def _evaluate_job(agent, job: tuple, preferences: dict) -> SuitabilityEvaluation:
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Evaluate this saved job using the preferences below.\n\n"
                        f"User preferences:\n{preferences['preference_text']}\n\n"
                        f"Company: {job[0]}\n"
                        f"Job title: {job[1]}\n"
                        f"Location: {job[2] or 'Not specified'}\n"
                        f"Employment type: {job[3] or 'Not specified'}\n"
                        f"Date posted: {job[4] or 'Not specified'}\n"
                        f"Job description:\n{job[5] or 'Not available'}\n"
                        f"Job URL: {job[6] or 'Not available'}"
                    ),
                }
            ]
        }
    )
    evaluation = result.get("structured_response")
    if not isinstance(evaluation, SuitabilityEvaluation):
        raise ValueError("The agent did not return a valid suitability assessment.")
    return evaluation


def _process_feedback(job: tuple, evaluation: dict, reason: str) -> tuple[str, bool]:
    updated_preferences = {"value": False}
    agent = create_feedback_agent(updated_preferences)
    current_preferences = get_user_preferences()
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "The user disagrees with this assessment. Decide whether "
                        "their feedback expresses a durable preference update. Use "
                        "the update tool only if appropriate, and do not modify "
                        "preferences for a job-specific exception.\n\n"
                        f"Current preferences:\n"
                        f"{current_preferences['preference_text']}\n\n"
                        f"Job: {job[0]} — {job[1]}\n"
                        f"Assessment:\n{json.dumps(evaluation, indent=2)}\n"
                        f"User's reason:\n{reason}"
                    ),
                }
            ]
        }
    )
    final_message = result["messages"][-1].content
    if isinstance(final_message, list):
        final_message = " ".join(
            item.get("text", "") for item in final_message if isinstance(item, dict)
        )
    return str(final_message), updated_preferences["value"]


def render() -> None:
    st.header("Job suitability")
    st.write(
        "Review saved job postings against your saved preferences."
    )

    preferences = get_user_preferences()
    with st.expander("Current user preferences"):
        st.write(preferences["preference_text"])

    try:
        jobs = get_saved_jobs()
    except sqlite3.Error as exc:
        st.error(f"Could not load saved jobs: {exc}")
        return

    if not jobs:
        st.info("No saved jobs are available. Scan career portals first.")
        return

    if "job_evaluations" not in st.session_state:
        st.session_state["job_evaluations"] = {}

    for job in jobs:
        job_key = _job_key(job)
        assessment_key = _evaluation_key(job, preferences)
        with st.expander(f"{job[0]} — {job[1]}"):
            st.write(f"**Location:** {job[2] or 'Not specified'}")
            st.write(f"**Employment type:** {job[3] or 'Not specified'}")
            st.write(f"**Description:** {job[5] or 'Not available'}")
            if job[6]:
                st.markdown(f"[View job posting]({job[6]})")

            if st.button("Evaluate suitability", key=f"evaluate_{job_key}"):
                try:
                    with st.spinner(f"Evaluating {job[1]}..."):
                        evaluation = _evaluate_job(
                            create_evaluation_agent(),
                            job,
                            preferences,
                        )
                    st.session_state["job_evaluations"][assessment_key] = (
                        evaluation.model_dump()
                    )
                    st.rerun()
                except (APIError, ValueError, RuntimeError) as exc:
                    st.error(f"Could not evaluate this job: {exc}")

            evaluation = st.session_state["job_evaluations"].get(assessment_key)
            if evaluation:
                if evaluation["suitability"] == "Suitable":
                    st.success("Suitable")
                else:
                    st.warning("Not Suitable")
                st.write(evaluation["reasoning"])
                if evaluation["matching_criteria"]:
                    st.write("**Matches:** " + "; ".join(evaluation["matching_criteria"]))
                if evaluation["concerns"]:
                    st.write("**Concerns:** " + "; ".join(evaluation["concerns"]))
                if evaluation["unknowns"]:
                    st.write("**Unknown:** " + "; ".join(evaluation["unknowns"]))

                with st.form(f"feedback_{job_key}"):
                    decision = st.radio(
                        "Do you agree with this assessment?",
                        ["Approve", "Do Not Approve"],
                        horizontal=True,
                        key=f"decision_{job_key}",
                    )
                    reason = st.text_area(
                        "If you do not approve, explain why",
                        key=f"reason_{job_key}",
                    )
                    submitted = st.form_submit_button("Submit feedback")

                if submitted:
                    if decision == "Do Not Approve" and not reason.strip():
                        st.error("Enter a reason for disagreeing with the assessment.")
                    elif decision == "Approve":
                        st.session_state[f"feedback_message_{job_key}"] = (
                            "Assessment approved."
                        )
                    else:
                        try:
                            with st.spinner("Reviewing your feedback..."):
                                message, preferences_changed = _process_feedback(
                                    job,
                                    evaluation,
                                    reason.strip(),
                                )
                            st.session_state[f"feedback_message_{job_key}"] = message
                            if preferences_changed:
                                st.session_state["job_evaluations"].clear()
                                st.rerun()
                        except (APIError, ValueError, RuntimeError) as exc:
                            st.error(f"Could not process your feedback: {exc}")

                feedback_message = st.session_state.get(
                    f"feedback_message_{job_key}"
                )
                if feedback_message:
                    st.info(feedback_message)
