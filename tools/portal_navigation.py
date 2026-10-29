import ipaddress
import json
import re
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from langchain.tools import tool
from playwright.async_api import (
    Error as PlaywrightError,
    Page as AsyncPage,
    TimeoutError as PlaywrightTimeoutError,
)


MAX_PORTAL_NAVIGATIONS = 25
MAX_PORTAL_ACTIONS = 60
MAX_PAGE_TEXT_LENGTH = 10000
MAX_DISCOVERED_LINKS = 120
MAX_INTERACTIVE_ELEMENTS = 100

INTERACTIVE_SELECTOR = (
    'a[href],button,input,select,textarea,[role="button"],[role="link"],'
    '[role="checkbox"],[role="combobox"],[role="option"],[role="radio"],'
    '[role="switch"],[role="menuitem"],[role="tab"],[role="searchbox"],'
    '[role="textbox"],[contenteditable="true"]'
)


def normalize_portal_url(url: str) -> str | None:
    """Canonicalize public HTTP(S) URLs for visit and duplicate detection."""
    try:
        parsed = urlsplit(urldefrag(url.strip())[0])
        hostname = parsed.hostname
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not hostname
            or parsed.username
            or parsed.password
            or hostname.lower() == "localhost"
            or hostname.lower().endswith((".localhost", ".local", ".internal"))
        ):
            return None

        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            return None

        port = parsed.port
        scheme = parsed.scheme.lower()
        host = hostname.lower()
        if ":" in host:
            host = f"[{host}]"
        netloc = host
        if port is not None and not (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        ):
            netloc = f"{netloc}:{port}"

        path = parsed.path or "/"
        if path != "/":
            path = path.rstrip("/") or "/"
        return urlunsplit((scheme, netloc, path, parsed.query, ""))
    except ValueError:
        return None


def _host(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def create_portal_navigation_tool(
    page: AsyncPage,
    portal_url: str,
    initial_html: str,
):
    """Create the click-only Playwright tool for an agent portal scan."""
    initial_url = normalize_portal_url(portal_url)
    if initial_url is None:
        raise ValueError(f"Unsupported or unsafe career portal URL: {portal_url}")

    discovered_links: dict[str, dict[str, str]] = {}
    visited_pages = {initial_url}
    failed_pages = set()
    portal_roots = {_host(initial_url): portal_url}
    statuses = [{"url": portal_url, "status": "scanned", "error": None}]
    navigation_count = 1
    action_count = 0

    def register_links(links: list[dict[str, str]], source_url: str) -> None:
        source_root = portal_roots.setdefault(_host(source_url), source_url)
        for link in links:
            if len(discovered_links) >= MAX_DISCOVERED_LINKS:
                break
            canonical_url = normalize_portal_url(link["url"])
            if (
                canonical_url is None
                or canonical_url == normalize_portal_url(source_url)
            ):
                continue
            discovered_links.setdefault(
                canonical_url,
                {
                    "url": link["url"],
                    "label": link["label"][:300],
                    "source_portal": source_root,
                },
            )
            target_host = _host(canonical_url)
            if target_host and target_host != _host(source_url):
                portal_roots.setdefault(target_host, link["url"])

    initial_soup = BeautifulSoup(initial_html, "html.parser")
    initial_links = [
        {
            "id": "",
            "label": anchor.get_text(" ", strip=True),
            "url": urljoin(portal_url, anchor["href"].strip()),
        }
        for anchor in initial_soup.select("a[href]")[:MAX_DISCOVERED_LINKS]
        if anchor.get_text(" ", strip=True)
    ]
    register_links(initial_links, portal_url)

    async def current_page_info() -> dict:
        current_url = page.url
        title = await page.title()
        page_data = await page.evaluate(
            """({selector, maxElements}) => {
                const visible = element =>
                    !!(element.offsetWidth || element.offsetHeight ||
                       element.getClientRects().length);
                const elements = [...document.querySelectorAll(selector)]
                    .filter(visible)
                    .slice(0, maxElements);
                const controls = elements.map((element, index) => {
                    const id = `element-${index}`;
                    element.setAttribute("data-apphelp-agent-id", id);
                    const labels = element.labels
                        ? [...element.labels].map(label => label.innerText.trim()).join(" ")
                        : "";
                    const text = (element.innerText || element.value || "").trim();
                    const options = element.tagName === "SELECT"
                        ? [...element.options].slice(0, 40).map(option => ({
                            label: option.label,
                            value: option.value,
                            selected: option.selected
                        }))
                        : [];
                    return {
                        id,
                        tag: element.tagName.toLowerCase(),
                        role: element.getAttribute("role") || "",
                        text: text.slice(0, 240),
                        label: (element.getAttribute("aria-label") || labels ||
                            element.getAttribute("placeholder") ||
                            element.getAttribute("name") || text).slice(0, 240),
                        type: element.getAttribute("type") || "",
                        value: element.value || "",
                        href: element.href || "",
                        disabled: !!element.disabled ||
                            element.getAttribute("aria-disabled") === "true",
                        checked: !!element.checked,
                        options
                    };
                });
                return {
                    text: document.body ? document.body.innerText : "",
                    controls
                };
            }""",
            {
                "selector": INTERACTIVE_SELECTOR,
                "maxElements": MAX_INTERACTIVE_ELEMENTS,
            },
        )
        links = [
            {"id": item["id"], "label": item["label"], "url": item["href"]}
            for item in page_data["controls"]
            if item["tag"] == "a" and item["href"]
        ]
        register_links(links, current_url)
        return {
            "url": current_url,
            "title": title,
            "text": page_data["text"][:MAX_PAGE_TEXT_LENGTH],
            "text_truncated": len(page_data["text"]) > MAX_PAGE_TEXT_LENGTH,
            "links": links[:MAX_DISCOVERED_LINKS],
            "interactive_elements": page_data["controls"],
            "navigation_count": navigation_count,
            "visited_page_count": len(visited_pages),
            "navigation_limit": MAX_PORTAL_NAVIGATIONS,
            "action_count": action_count,
            "action_limit": MAX_PORTAL_ACTIONS,
        }

    async def tool_result(message: str) -> str:
        try:
            info = await current_page_info()
        except (PlaywrightError, PlaywrightTimeoutError) as exc:
            return f"{message}\nCould not inspect the current page: {exc}"
        return f"{message}\nUpdated page information:\n{json.dumps(info, ensure_ascii=False)}"

    async def action_error(message: str) -> str:
        statuses.append(
            {"url": page.url, "status": "action_failed", "error": message}
        )
        return await tool_result(message)

    def begin_action() -> str | None:
        nonlocal action_count
        if action_count >= MAX_PORTAL_ACTIONS:
            return "Portal action limit reached. Stop interacting and return the results found."
        action_count += 1
        return None

    def find_element(element_id: str):
        if not re.fullmatch(r"element-\d{1,3}", element_id):
            return None
        return page.locator(f'[data-apphelp-agent-id="{element_id}"]')

    @tool
    async def click_portal_element(element_id: str) -> str:
        """List current control IDs when empty; otherwise click the inspected control."""
        nonlocal navigation_count
        limit_message = begin_action()
        if limit_message:
            return await tool_result(limit_message)
        if not element_id:
            return await tool_result(
                "No element ID supplied. Choose an ID from interactive_elements "
                "and call this tool again to click it."
            )
        if navigation_count >= MAX_PORTAL_NAVIGATIONS:
            return await tool_result("Portal navigation limit reached. Stop exploring and return the results found.")
        element = find_element(element_id)
        if element is None or await element.count() == 0:
            return await action_error(
                "That element is missing or stale. Call this tool with an empty "
                "element_id to refresh the control IDs, then retry."
            )
        if not await element.is_visible() or not await element.is_enabled():
            return await action_error("That element is not currently visible and enabled.")
        target_url: str | None = None
        href = await element.get_attribute("href")
        if href:
            target_url = normalize_portal_url(urljoin(page.url, href))
            current_target = normalize_portal_url(page.url)
            if target_url is None:
                return await action_error("That link is not a supported public HTTP(S) URL.")
            if target_url != current_target and target_url not in discovered_links:
                return await action_error("That link was not discovered on a scanned page.")
            if target_url in failed_pages:
                return await tool_result("That link already failed to load; do not retry it.")
            if target_url != current_target and target_url in visited_pages:
                return await tool_result("That destination has already been scanned.")
        previous_url = normalize_portal_url(page.url)
        try:
            if await element.get_attribute("target") == "_blank":
                await element.evaluate("(node) => node.removeAttribute('target')")
            await element.click(timeout=5000)
            print(
                f"Clicked portal element {element_id} on {page.url}.",
                flush=True,
            )
            try:
                await page.wait_for_load_state(
                    "domcontentloaded",
                    timeout=3000,
                )
            except PlaywrightTimeoutError:
                pass
            await page.wait_for_timeout(500)
            current_url = normalize_portal_url(page.url)
            if current_url and current_url != previous_url:
                if current_url not in visited_pages:
                    visited_pages.add(current_url)
                    navigation_count += 1
                    portal_roots.setdefault(_host(current_url), page.url)
                    if _host(current_url) != _host(previous_url):
                        portal_roots[_host(current_url)] = page.url
                        if target_url in discovered_links:
                            discovered_links[target_url]["source_portal"] = page.url
                    statuses.append(
                        {"url": page.url, "status": "scanned", "error": None}
                    )
            return await tool_result(f"Clicked {element_id}.")
        except (PlaywrightError, PlaywrightTimeoutError) as exc:
            current_url = normalize_portal_url(page.url)
            if current_url and current_url != previous_url:
                if current_url not in visited_pages:
                    visited_pages.add(current_url)
                    navigation_count += 1
                    portal_roots.setdefault(_host(current_url), page.url)
                    statuses.append(
                        {"url": page.url, "status": "scanned", "error": None}
                    )
            elif href and target_url and target_url != previous_url:
                failed_pages.add(target_url)
            return await action_error(f"Click failed for {element_id}: {exc}")

    # Tools to add later:
    # inspect_portal_page: return current page text, links, and visible controls.
    # fill_portal_field: enter text into a page field.
    # select_portal_option: choose an option in a native dropdown.
    # set_portal_checkbox: check or uncheck a checkbox.
    # navigate_to_portal_url: open a discovered portal URL directly.
    # scroll_portal_page: scroll to reveal additional content and controls.
    # extract_job_listing_urls: return discovered links for job-listing review.
    tool_list = [click_portal_element]
    return tool_list, discovered_links, statuses
