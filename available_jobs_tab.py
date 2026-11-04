import asyncio
from contextlib import closing
import os
import re
import sqlite3
import sys
from urllib.parse import urljoin

import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from openai import APIError
from playwright.async_api import (
    Browser as AsyncBrowser,
    Error as PlaywrightError,
    Page as AsyncPage,
    async_playwright,
)
from pydantic import BaseModel

from career_portals_tab import get_portals
from config import (
    DATABASE_PATH,
    MODEL,
    PAGE_TIMEOUT_SECONDS,
)
from prompts.career_portal_scan_system import CAREER_PORTAL_SCAN_SYSTEM_PROMPT
from prompts.career_portal_scan_user import CAREER_PORTAL_SCAN_USER_PROMPT
from prompts.job_page_extraction_system import JOB_PAGE_EXTRACTION_SYSTEM_PROMPT
from prompts.job_page_extraction_user import JOB_PAGE_EXTRACTION_USER_PROMPT
from tools.portal_navigation import (
    create_portal_navigation_tool,
    normalize_portal_url,
)
from user_preferences import get_user_preferences, save_user_preferences


class Job(BaseModel):
    """Structured details captured for one career-page job opening."""

    job_title: str
    company: str | None = None
    location: str | None = None
    employment_type: str | None = None
    date_posted: str | None = None
    description: str | None = None
    job_url: str | None = None


class JobsResponse(BaseModel):
    """Structured list of jobs returned by the extraction agent."""

    jobs: list[Job]


def initialize_jobs_table() -> None:
    """Create the latest-scan jobs table if it does not exist."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS available_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company TEXT NOT NULL,
                    job_title TEXT NOT NULL,
                    location TEXT,
                    employment_type TEXT,
                    date_posted TEXT,
                    description TEXT,
                    job_url TEXT,
                    career_portal TEXT NOT NULL,
                    scanned_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )


def replace_saved_jobs(jobs: list[dict]) -> None:
    """Replace the saved jobs with results from the latest scan."""
    initialize_jobs_table()
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            connection.execute("DELETE FROM available_jobs")
            connection.executemany(
                """
                INSERT INTO available_jobs (
                    company, job_title, location, employment_type, date_posted,
                    description, job_url, career_portal
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        job["company"],
                        job["job_title"],
                        job.get("location"),
                        job.get("employment_type"),
                        job.get("date_posted"),
                        job.get("description"),
                        job.get("job_url"),
                        job["career_portal"],
                    )
                    for job in jobs
                ],
            )


def add_new_saved_jobs(jobs: list[dict]) -> int:
    """Append jobs not already saved, matching by URL or company and title."""
    initialize_jobs_table()
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            existing_jobs = connection.execute(
                "SELECT company, job_title, job_url FROM available_jobs"
            ).fetchall()
            known_keys = set()
            for company, title, job_url in existing_jobs:
                known_keys.update(_job_identity_keys(company, title, job_url))

            new_jobs = []
            for job in jobs:
                keys = _job_identity_keys(
                    job["company"],
                    job["job_title"],
                    job.get("job_url"),
                )
                if known_keys.intersection(keys):
                    continue
                known_keys.update(keys)
                new_jobs.append(job)

            connection.executemany(
                """
                INSERT INTO available_jobs (
                    company, job_title, location, employment_type, date_posted,
                    description, job_url, career_portal
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        job["company"],
                        job["job_title"],
                        job.get("location"),
                        job.get("employment_type"),
                        job.get("date_posted"),
                        job.get("description"),
                        job.get("job_url"),
                        job["career_portal"],
                    )
                    for job in new_jobs
                ],
            )
    return len(new_jobs)


def _job_identity_keys(
    company: str,
    title: str,
    job_url: str | None,
) -> set[tuple[str, ...]]:
    """Identify a job by its URL, or by company and title when no URL exists."""
    canonical_url = normalize_portal_url(job_url) if job_url else None
    if canonical_url:
        return {("url", canonical_url)}
    return {("title", company.strip().casefold(), title.strip().casefold())}


def get_saved_jobs() -> list[tuple]:
    """Return jobs saved by the most recent scan."""
    initialize_jobs_table()
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        return connection.execute(
            """
            SELECT company, job_title, location, employment_type, date_posted,
                   description, job_url, career_portal, scanned_at
            FROM available_jobs
            ORDER BY company COLLATE NOCASE, job_title COLLATE NOCASE, id
            """
        ).fetchall()


def deduplicate_jobs(jobs: list[dict]) -> list[dict]:
    """Keep one record per discovered listing URL and merge any missing fields."""
    unique_jobs = []
    job_indexes = {}
    for job in jobs:
        canonical_url = (
            normalize_portal_url(job["job_url"]) if job.get("job_url") else None
        )
        key = (
            ("url", canonical_url)
            if canonical_url
            else (
                "title",
                str(job.get("job_title", "")).casefold(),
                str(job.get("company", "")).casefold(),
            )
        )
        existing_index = job_indexes.get(key)
        if existing_index is None:
            job_indexes[key] = len(unique_jobs)
            unique_jobs.append(job)
            continue

        existing_job = unique_jobs[existing_index]
        for field in (
            "location",
            "employment_type",
            "date_posted",
            "description",
        ):
            if not existing_job.get(field) and job.get(field):
                existing_job[field] = job[field]
    return unique_jobs


def extract_visible_text(html: str) -> str:
    """Remove non-content elements and return readable text from rendered HTML."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select(
        "script, style, nav, footer, header, noscript, svg, form, iframe"
    ):
        tag.decompose()
    content = soup.find("main") or soup.find("article") or soup.body or soup
    lines = (
        re.sub(r"[ \t]+", " ", line).strip()
        for line in content.get_text("\n", strip=True).splitlines()
    )
    return "\n".join(line for line in lines if line)


async def load_page(page: AsyncPage, url: str) -> str:
    """Open a page and return its initially rendered HTML for agent inspection."""
    await page.goto(
        url,
        wait_until="domcontentloaded",
        timeout=PAGE_TIMEOUT_SECONDS * 1000,
    )
    await page.wait_for_timeout(1000)
    return await page.content()


async def load_job_html(url: str, browser: AsyncBrowser) -> str:
    """Render one job page and return its HTML."""
    page = await browser.new_page()
    try:
        await page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=PAGE_TIMEOUT_SECONDS * 1000,
        )
        await page.wait_for_timeout(1000)
        return await page.content()
    finally:
        await page.close()


async def get_jobs_from_portal(
    model: ChatOpenAI,
    company: str,
    portal_url: str,
    browser: AsyncBrowser,
) -> list[dict]:
    """Use an LLM agent and stateful browser tools to scan a portal recursively."""
    if normalize_portal_url(portal_url) is None:
        raise ValueError(f"Unsupported or unsafe career portal URL: {portal_url}")
    page = await browser.new_page()
    try:
        html = await load_page(page, portal_url)
        soup = BeautifulSoup(html, "html.parser")
        page_title = soup.title.get_text(" ", strip=True) if soup.title else ""
        page_text = extract_visible_text(html)
        print("\n\n\n\n\n\n\n\n page text: ", page_text, flush=True)
        if not page_text:
            raise ValueError("No readable job details found.")

        portal_tools = create_portal_navigation_tool(page, portal_url)
        portal_agent = create_agent(
            model=model,
            tools=portal_tools,
            system_prompt=CAREER_PORTAL_SCAN_SYSTEM_PROMPT,
            response_format=JobsResponse,
        )
        result = await portal_agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": CAREER_PORTAL_SCAN_USER_PROMPT.format(
                            company=company,
                            portal_url=portal_url,
                            page_title=page_title,
                            page_text=page_text,
                        ),
                    }
                ]
            },
            config={"recursion_limit": 180},
        )
        structured_response = result.get("structured_response")
        print(f"Structured response from portal agent: {structured_response}", flush=True)
        if not isinstance(structured_response, JobsResponse):
            raise ValueError("The agent did not return a valid structured jobs response.")

        jobs = []
        seen_jobs = set()
        for job in structured_response.jobs:
            job_url = (
                normalize_portal_url(urljoin(portal_url, job.job_url))
                if job.job_url
                else None
            )
            if job_url == normalize_portal_url(portal_url):
                job_url = None
            dedupe_key = (
                ("url", job_url)
                if job_url
                else ("title", job.job_title.casefold(), company.casefold())
            )
            if dedupe_key in seen_jobs:
                continue
            seen_jobs.add(dedupe_key)
            job_data = job.model_dump()
            job_data["company"] = job.company or company
            job_data["job_url"] = job_url
            job_data["career_portal"] = portal_url
            jobs.append(job_data)

        return jobs
    finally:
        await page.close()


async def get_job_details(
    agent,
    job: dict,
    browser: AsyncBrowser,
) -> Job:
    """Read a job's own page and extract its structured details."""
    html = await load_job_html(job["job_url"], browser)
    page_title = BeautifulSoup(html, "html.parser").title
    page_title = page_title.get_text(" ", strip=True) if page_title else ""
    page_text = extract_visible_text(html)
    if not page_text:
        raise ValueError("No readable job details found on the job page.")

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": JOB_PAGE_EXTRACTION_USER_PROMPT.format(
                        company=job["company"],
                        job_title=job["job_title"],
                        job_url=job["job_url"],
                        page_title=page_title,
                        page_text=page_text,
                    ),
                }
            ]
        }
    )
    structured_response = result.get("structured_response")
    if not isinstance(structured_response, Job):
        raise ValueError("The agent did not return valid details for this job page.")
    return structured_response


async def _scan_all_portals_async(portals: list[tuple[int, str, str]]):
    """Scan all portals asynchronously and collect per-portal failures as warnings."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY in your .env file to scan portals.")
    model = ChatOpenAI(
        model=MODEL,
        api_key=api_key,
        use_responses_api=True,
    )
    details_agent = create_agent(
        model=model,
        tools=[],
        system_prompt=JOB_PAGE_EXTRACTION_SYSTEM_PROMPT,
        response_format=Job,
    )
    jobs = []
    portal_jobs_list = []
    successful_portal_count = 0
    warnings = []
    portal_scan_statuses: list[dict[str, str | None]] = []
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(headless=False)
        except PlaywrightError as exc:
            raise ValueError(
                "Could not start Playwright Chromium. Install the browser with "
                "python -m playwright install chromium and try again."
            ) from exc

        try:
            # Reuse one browser for every portal; each portal gets a fresh page.
            for _, company, portal_url in portals:
                print(f"Scanning {company} ({portal_url})...", flush=True)
                try:
                    portal_jobs = await get_jobs_from_portal(
                        model,
                        company,
                        portal_url,
                        browser,
                    )
                except (APIError, PlaywrightError, TimeoutError, ValueError) as exc:
                    portal_scan_statuses.append(
                        {
                            "url": portal_url,
                            "status": "failed",
                            "error": str(exc),
                        }
                    )
                    warning = f"{company}: could not scan {portal_url}: {exc}"
                    warnings.append(warning)
                    print(f"Scan warning: {warning}", flush=True)
                    continue
                successful_portal_count += 1
                print(f"{company}: found {len(portal_jobs)} openings.", flush=True)
                portal_jobs_list.extend(portal_jobs)

            portal_jobs_list = deduplicate_jobs(portal_jobs_list)
            total_openings = len(portal_jobs_list)
            print(
                f"Found {total_openings} available openings across "
                f"{successful_portal_count} successfully scanned career portals.",
                flush=True,
            )
            scanned_count = 0
            skipped_count = 0
            failed_count = 0

            for index, job in enumerate(portal_jobs_list, start=1):
                if not job["job_url"]:
                    skipped_count += 1
                    warnings.append(
                        f"{job['job_title']} ({job['company']}): no specific "
                        "job-page link was found; details are limited to the "
                        "career-page listing."
                    )
                    status = "skipped: no job-page link"
                else:
                    print(
                        f"[{index}/{total_openings}] Scanning details for "
                        f"{job['job_title']} ({job['job_url']})...",
                        flush=True,
                    )
                    try:
                        details = await get_job_details(
                            details_agent, job, browser
                        )
                    except (
                        APIError,
                        PlaywrightError,
                        TimeoutError,
                        ValueError,
                    ) as exc:
                        failed_count += 1
                        warning = (
                            f"{job['job_title']} ({job['company']}): could not "
                            f"read {job['job_url']}: {exc}"
                        )
                        warnings.append(warning)
                        print(f"Job detail warning: {warning}", flush=True)
                        status = "failed"
                    else:
                        scanned_count += 1
                        job["job_title"] = details.job_title or job["job_title"]
                        job["company"] = details.company or job["company"]
                        job["location"] = details.location or job["location"]
                        job["employment_type"] = (
                            details.employment_type or job["employment_type"]
                        )
                        job["date_posted"] = (
                            details.date_posted or job["date_posted"]
                        )
                        job["description"] = (
                            details.description or job["description"]
                        )
                        status = "scanned"

                print(
                    f"[{index}/{total_openings}] {status}. "
                    f"Details scanned: {scanned_count}; skipped: {skipped_count}; "
                    f"failed: {failed_count}.",
                    flush=True,
                )
            jobs.extend(portal_jobs_list)

            print(
                f"Job detail scan complete: {scanned_count}/{total_openings} "
                f"openings scanned; {skipped_count} skipped; {failed_count} "
                "failed.",
                flush=True,
            )
        finally:
            await browser.close()
    warnings.extend(
        "Portal scan status: "
        f"{status['url']}: {status['status']}"
        + (f": {status['error']}" if status["error"] else "")
        for status in portal_scan_statuses
    )
    return jobs, warnings


def scan_all_portals(portals: list[tuple[int, str, str]]):
    """Run the async scan and return jobs and warnings."""
    try:
        return asyncio.run(
            _scan_all_portals_async(portals),
            loop_factory=asyncio.ProactorEventLoop if sys.platform == "win32" else None,
        )
    except NotImplementedError as exc:
        raise RuntimeError(
            "Playwright browser startup requires a Windows Proactor event loop. "
            "The scan was isolated from Streamlit but subprocess creation failed."
        ) from exc


def _render_user_preferences() -> None:
    """Show and update the preferences used by the suitability evaluator."""
    try:
        preferences = get_user_preferences()
    except (RuntimeError, sqlite3.Error) as exc:
        st.error(f"Could not load user preferences: {exc}")
        return

    with st.expander("View or update user preferences"):
        with st.form("available_jobs_preferences_form"):
            preference_text = st.text_area(
                "Describe your job preferences",
                value=preferences["preference_text"],
                height=180,
            )
            submitted = st.form_submit_button("Save preferences", type="primary")

        if not submitted:
            return
        if not preference_text.strip():
            st.error("Enter your job preferences before saving.")
            return
        try:
            save_user_preferences(preference_text.strip())
        except sqlite3.Error as exc:
            st.error(f"Could not save user preferences: {exc}")
            return
        st.success("User preferences updated.")


def render() -> None:
    """Render the available-jobs screen and handle scans and their results."""
    st.header("Available jobs")
    st.write(
        "Scan each saved career portal with Playwright. Dynamically loaded page "
        "content, interactive filters, and relevant linked recruitment portals "
        "are explored by the agent to identify current job openings."
    )
    _render_user_preferences()

    portals = get_portals()
    scan_all = False
    if not portals:
        st.info("Add at least one career portal before starting a scan.")
    else:
        st.subheader("Scan an individual career portal")
        st.caption(
            "Existing saved jobs are kept; individual scans add only jobs "
            "that are not already saved."
        )
        for portal_id, company, portal_url in portals:
            company_column, url_column, scan_column = st.columns([2, 5, 1])
            company_column.write(f"**{company}**")
            url_column.write(portal_url)
            if scan_column.button(
                "Scan jobs",
                key=f"scan_jobs_portal_{portal_id}",
            ):
                warnings = []
                portal = (portal_id, company, portal_url)
                st.session_state["scan_completed"] = False
                try:
                    with st.spinner(f"Scanning {company}..."):
                        jobs, warnings = scan_all_portals([portal])
                        failed_prefix = (
                            f"{company}: could not scan {portal_url}:"
                        )
                        portal_failed = any(
                            warning.startswith(failed_prefix)
                            for warning in warnings
                        )
                        if not portal_failed:
                            added_count = add_new_saved_jobs(jobs)

                    if portal_failed:
                        st.error(f"Could not scan {company}'s career portal.")
                    else:
                        st.success(
                            f"Scan complete for {company}: found {len(jobs)} "
                            f"jobs; added {added_count} new jobs."
                        )
                    for warning in warnings:
                        st.warning(warning)
                except sqlite3.Error as exc:
                    st.error(f"Could not save scanned jobs: {exc}")
                except ValueError as exc:
                    st.error(str(exc))
                except (
                    APIError,
                    PlaywrightError,
                    TimeoutError,
                    RuntimeError,
                ) as exc:
                    st.error(f"Could not complete the scan for {company}: {exc}")

        st.divider()
        scan_all = st.button("Scan all career portals", type="primary")
    if portals and scan_all:
        st.session_state["scan_completed"] = False
        st.session_state["scan_warnings"] = []
        try:
            with st.spinner(
                "Exploring career portals, filters, and individual job pages..."
            ):
                jobs, warnings = scan_all_portals(portals)
            replace_saved_jobs(jobs)
            st.session_state["scan_warnings"] = warnings
            # Keep results available across Streamlit reruns.
            st.session_state["scan_completed"] = True
        except sqlite3.Error as exc:
            st.error(f"Could not save scanned jobs to the database: {exc}")
        except ValueError as exc:
            st.error(str(exc))
        except (APIError, PlaywrightError, TimeoutError, RuntimeError) as exc:
            st.error(f"Could not complete the scan: {exc}")

    try:
        saved_jobs = get_saved_jobs()
    except sqlite3.Error as exc:
        st.error(f"Could not load saved jobs from the database: {exc}")
        return

    if st.session_state.get("scan_completed"):
        st.success(f"Saved {len(saved_jobs)} available job openings.")

        warnings = st.session_state.get("scan_warnings", [])
        if warnings:
            with st.expander(f"Scan reports ({len(warnings)})"):
                for warning in warnings:
                    if warning.startswith("Portal scan status:"):
                        report = warning[len("Portal scan status: "):]
                        if ": failed" in report or ": action_failed" in report:
                            st.warning(report)
                        else:
                            st.info(report)
                    else:
                        st.warning(warning)

    st.subheader("Latest saved jobs")
    if saved_jobs:
        st.dataframe(
            pd.DataFrame(
                saved_jobs,
                columns=[
                    "Company",
                    "Job title",
                    "Location",
                    "Employment type",
                    "Date posted",
                    "Description",
                    "Job URL",
                    "Career portal",
                    "Last scanned",
                ],
            ),
            column_config={
                "Job URL": st.column_config.LinkColumn("Job URL"),
                "Career portal": st.column_config.LinkColumn("Career portal"),
            },
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No jobs have been saved yet. Run a scan to populate this table.")