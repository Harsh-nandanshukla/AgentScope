

from __future__ import annotations

import os
from typing import Any

import requests

API_BASE_URL = os.getenv("AGENTSCOPE_API_URL", "http://127.0.0.1:8001").rstrip("/")

# /evaluate runs a full agent query plus the LLM judge, so it can
# legitimately take a while; /score/{run_id} runs the same judge call
# for an already-stored run. Everything else is a simple DB read.
DEFAULT_TIMEOUT_SECONDS = 15
SCORING_TIMEOUT_SECONDS = 120


class ApiError(Exception):
    """Raised when the backend is unreachable or returns a non-2xx response."""


def _raise_for_status(response: requests.Response) -> None:
    if response.ok:
        return

    if response.status_code == 429:
        raise ApiError(
            "Rate limit reached: 5 queries per hour. "
            "Please try again later."
        )

    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text

    raise ApiError(f"{response.status_code}: {detail}")

def get_health() -> dict[str, Any]:
    """GET /health."""
    response = requests.get(f"{API_BASE_URL}/health", timeout=DEFAULT_TIMEOUT_SECONDS)
    _raise_for_status(response)
    return response.json()


def post_evaluate(query: str) -> dict[str, Any]:
    """POST /evaluate -- matches EvaluateRequest/EvaluateResponse in api/schemas.py."""
    response = requests.post(
        f"{API_BASE_URL}/evaluate", json={"query": query}, timeout=SCORING_TIMEOUT_SECONDS
    )
    _raise_for_status(response)
    return response.json()


def get_runs() -> list[dict[str, Any]]:
    """GET /runs -- matches list[RunSummary] in api/schemas.py."""
    response = requests.get(f"{API_BASE_URL}/runs", timeout=DEFAULT_TIMEOUT_SECONDS)
    _raise_for_status(response)
    return response.json()


def get_run(run_id: str) -> dict[str, Any]:
    """GET /runs/{run_id} -- matches RunDetail in api/schemas.py."""
    response = requests.get(f"{API_BASE_URL}/runs/{run_id}", timeout=DEFAULT_TIMEOUT_SECONDS)
    _raise_for_status(response)
    return response.json()


def post_score(run_id: str) -> dict[str, Any]:
    """POST /score/{run_id} -- matches ScoreResponse in api/schemas.py."""
    response = requests.post(
        f"{API_BASE_URL}/score/{run_id}", timeout=SCORING_TIMEOUT_SECONDS
    )
    _raise_for_status(response)
    return response.json()
