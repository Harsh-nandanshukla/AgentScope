"""Tool definitions for the AgentScope test agent.
"""

from __future__ import annotations

from typing import Annotated

import numexpr
import requests
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from agent import config  # noqa: F401  (ensures .env is loaded before tools read env vars)
from agent.state import AgentState

tavily_search = TavilySearchResults(
    name="tavily_search",
    max_results=5,
    description="Search the web for current or factual information.",
)

# Wikipedia's own REST/action API, called directly with `requests` -- not
# the unofficial `wikipedia` PyPI package (langchain_community's
# WikipediaAPIWrapper/WikipediaQueryRun used it previously). That package
# calls `r.json()` on Wikipedia's response with no status/content-type
# check, so any non-JSON response (rate limiting, a block page, a
# transient network hiccup) raises an uncaught requests.exceptions.
# JSONDecodeError that crashes the whole LangGraph run. Calling the API
# ourselves lets us check the response and fail gracefully instead.
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_REQUEST_TIMEOUT_SECONDS = 10
WIKIPEDIA_MAX_SUMMARY_CHARS = 2000
# Wikimedia's API etiquette policy rejects requests carrying the default
# `python-requests/x.x` User-Agent (typically with a 403) -- a
# descriptive one identifying the calling application is required.
WIKIPEDIA_USER_AGENT = "AgentScope-TestAgent/1.0 (LangGraph evaluation test agent; educational project)"


@tool
def wikipedia_search(query: str) -> str:
    """Look up a summary of a topic on Wikipedia.

    Args:
        query: The topic or search phrase to look up.
    """
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 1,
        "prop": "extracts",
        "exintro": True,
        "explaintext": True,
        "redirects": 1,
        "format": "json",
    }
    try:
        response = requests.get(
            WIKIPEDIA_API_URL,
            params=params,
            headers={"User-Agent": WIKIPEDIA_USER_AGENT},
            timeout=WIKIPEDIA_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        return f"Error searching Wikipedia for {query!r}: {exc}"

    pages = (data.get("query") or {}).get("pages")
    if not pages:
        return f"No Wikipedia results found for {query!r}."

    page = next(iter(pages.values()))
    title = page.get("title", query)
    summary = (page.get("extract") or "").strip()
    if not summary:
        return f"No Wikipedia summary available for {query!r} (matched page: {title})."

    if len(summary) > WIKIPEDIA_MAX_SUMMARY_CHARS:
        summary = summary[:WIKIPEDIA_MAX_SUMMARY_CHARS] + "...(truncated)"

    return f"Page: {title}\nSummary: {summary}"


@tool
def calculator(expression: str) -> str:
    """Evaluate a numeric arithmetic expression and return the result.

    Args:
        expression: A standard arithmetic expression, e.g. "12 * (3 + 4) / 2".
    """
    try:
        result = numexpr.evaluate(expression).item()
    except Exception as exc:
        return f"Error evaluating expression: {exc}"
    return str(result)


@tool
def add_note(
    note: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Save a short note to the scratchpad for later reference.

    Args:
        note: The fact, intermediate result, or reminder to save.
    """
    return Command(
        update={
            "notes": [note],
            "messages": [
                ToolMessage(content=f"Saved note: {note}", tool_call_id=tool_call_id)
            ],
        }
    )


@tool
def read_notes(state: Annotated[AgentState, InjectedState]) -> str:
    """Return every note saved to the scratchpad so far, in order."""
    notes = state.get("notes", [])
    if not notes:
        return "No notes saved yet."
    return "\n".join(f"{i + 1}. {n}" for i, n in enumerate(notes))


TOOLS = [tavily_search, wikipedia_search, calculator, add_note, read_notes]
