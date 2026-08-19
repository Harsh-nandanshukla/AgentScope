"""Benchmark runner for the AgentScope scientific-validation pilot.

Executes benchmark/dataset.json's cases and records AgentScope's own
evaluation outputs for later comparison against the dataset's
independent human ground truth (see evaluate_metrics.py). This module
never writes a ground-truth label -- it only ever writes to a result's
"agentscope_result" section, and evaluate_metrics.py is responsible for
keeping the two apart.

Two case sources, both reusing existing, unmodified AgentScope code
paths rather than reimplementing any evaluation logic:

- "organic" cases call the existing FastAPI backend's POST /evaluate
  endpoint over plain HTTP (a real LangGraph agent run, LangSmith trace,
  ingest, and score -- exactly the production path).
- "constructed" cases can't go through /evaluate (there is no query that
  reliably forces a real agent run to violate a specific detector's
  check). Instead this runner inserts a deliberately-crafted Run/Step
  row directly via the existing, unmodified database.py/models.py ORM
  (the same tables ingest.py already writes to), tagged with
  agent_name="agentscope-benchmark-fixture" so they're identifiable
  among real production runs, then calls the existing POST
  /score/{run_id} endpoint -- the same aggregation code a real run goes
  through.

Run from the repository root:

    python -m benchmark.run_benchmark --dry-run
    python -m benchmark.run_benchmark --limit 2 --output benchmark/results/smoke_test.json
    python -m benchmark.run_benchmark --output benchmark/results/full_pilot.json

See benchmark/README.md for environment/setup requirements.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

BENCHMARK_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BENCHMARK_DIR / "dataset.json"

# Matches dashboard/api_client.py's env var name for consistency, but this
# module deliberately does not import dashboard/api_client.py -- the
# benchmark stays independent of the frontend's code path and talks to
# the backend over plain HTTP itself.
import os

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
API_BASE_URL = os.getenv("AGENTSCOPE_API_URL", DEFAULT_API_BASE_URL).rstrip("/")

EVALUATE_TIMEOUT_SECONDS = 180
SCORE_TIMEOUT_SECONDS = 180
FIXTURE_AGENT_NAME = "agentscope-benchmark-fixture"


class BenchmarkError(Exception):
    """Raised for benchmark-runner-specific failures (not AgentScope failures)."""


def load_dataset(path: Path) -> dict[str, Any]:
    """Load and minimally validate the benchmark dataset's structure.

    Checks structure only (required keys, unique case_ids, known source
    values) -- does not touch the network or the database. This is what
    --dry-run exercises.
    """
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    if "cases" not in data or not isinstance(data["cases"], list):
        raise BenchmarkError("dataset.json must have a top-level 'cases' list.")

    seen_ids: set[str] = set()
    for i, case in enumerate(data["cases"]):
        for required_key in ("case_id", "category", "source", "ground_truth"):
            if required_key not in case:
                raise BenchmarkError(f"cases[{i}] is missing required key '{required_key}'.")

        case_id = case["case_id"]
        if case_id in seen_ids:
            raise BenchmarkError(f"Duplicate case_id found: {case_id}")
        seen_ids.add(case_id)

        source = case["source"]
        if source not in ("organic", "constructed"):
            raise BenchmarkError(f"{case_id}: unknown source '{source}' (expected organic/constructed).")
        if source == "organic" and not case.get("query"):
            raise BenchmarkError(f"{case_id}: organic case is missing a 'query'.")
        if source == "constructed" and not case.get("construction"):
            raise BenchmarkError(f"{case_id}: constructed case is missing a 'construction' block.")

    return data


# --- Organic execution: existing FastAPI backend over HTTP -----------------


def run_organic_case(query: str) -> dict[str, Any]:
    """POST /evaluate for one organic case and return its JSON body.

    Reuses the existing, unmodified /evaluate endpoint -- the real
    LangGraph agent run, LangSmith trace, ingest, and score, exactly as
    a real user query would go through it.
    """
    response = requests.post(
        f"{API_BASE_URL}/evaluate",
        json={"query": query},
        timeout=EVALUATE_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


# --- Constructed execution: direct fixture insert + existing /score --------


def _build_fixture_run(construction: dict[str, Any]) -> uuid.UUID:
    """Insert one deliberately-crafted Run + its Steps via the existing ORM.

    Uses database.py's get_session() and models.py's Run/Step exactly as
    ingest.py already does -- neither module is modified, only imported.
    Imported lazily (not at module load time) so --dry-run and --help
    work without a live database connection or a populated .env.
    """
    from database import get_session
    from models import Run, Step

    run_spec = construction["run"]
    step_specs = construction["steps"]

    run_id = uuid.uuid4()
    with get_session() as session:
        session.add(
            Run(
                run_id=run_id,
                agent_name=run_spec.get("agent_name", FIXTURE_AGENT_NAME),
                status=run_spec.get("status"),
                total_tokens=run_spec.get("total_tokens"),
                total_latency_ms=run_spec.get("total_latency_ms"),
                start_time=datetime.now(timezone.utc),
            )
        )
        for step_spec in step_specs:
            session.add(
                Step(
                    step_id=uuid.uuid4(),
                    run_id=run_id,
                    node_name=step_spec.get("node_name"),
                    tool_name=step_spec.get("tool_name"),
                    tool_args=step_spec.get("tool_args"),
                    output=step_spec.get("output"),
                    tokens=step_spec.get("tokens"),
                    latency_ms=step_spec.get("latency_ms"),
                    step_index=step_spec.get("step_index"),
                )
            )

    return run_id


def run_constructed_case(construction: dict[str, Any]) -> dict[str, Any]:
    """Build a fixture run, then score it via the existing POST /score/{run_id}."""
    run_id = _build_fixture_run(construction)
    response = requests.post(
        f"{API_BASE_URL}/score/{run_id}",
        timeout=SCORE_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return {"run_id": str(run_id), "evaluation": response.json()}


# --- Case dispatch -----------------------------------------------------


def execute_case(case: dict[str, Any]) -> dict[str, Any]:
    """Execute one case (organic or constructed) and return its recorded result.

    Never raises for an AgentScope-side failure (HTTP error, timeout,
    etc.) -- those are captured into the result's "error" field so one
    bad case doesn't abort the whole batch. Only a BenchmarkError (a
    problem with the runner/dataset itself) propagates.
    """
    case_id = case["case_id"]
    source = case["source"]
    result: dict[str, Any] = {
        "case_id": case_id,
        "category": case["category"],
        "source": source,
        "run_id": None,
        "agentscope_result": None,
        "error": None,
    }

    try:
        if source == "organic":
            response_body = run_organic_case(case["query"])
            result["run_id"] = response_body.get("run_id")
            result["agentscope_result"] = {
                "answer": response_body.get("answer"),
                "evaluation": response_body.get("evaluation"),
            }
        else:
            outcome = run_constructed_case(case["construction"])
            result["run_id"] = outcome["run_id"]
            result["agentscope_result"] = {"evaluation": outcome["evaluation"]}
    except requests.exceptions.RequestException as exc:
        result["error"] = f"HTTP request failed: {exc}"
    except Exception as exc:  # noqa: BLE001 -- recorded, not swallowed silently
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def run_benchmark(
    dataset: dict[str, Any], case_ids: list[str] | None = None, limit: int | None = None
) -> dict[str, Any]:
    """Execute the selected cases and return the full results document."""
    cases = dataset["cases"]
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c["case_id"] in wanted]
    if limit is not None:
        cases = cases[:limit]

    results = []
    for case in cases:
        print(f"Running {case['case_id']} ({case['category']}, {case['source']})...", file=sys.stderr)
        result = execute_case(case)
        if result["error"]:
            print(f"  -> ERROR: {result['error']}", file=sys.stderr)
        else:
            print(f"  -> run_id={result['run_id']}", file=sys.stderr)
        results.append(result)

    return {
        "benchmark_version": dataset.get("benchmark_version"),
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "api_base_url": API_BASE_URL,
        "case_count": len(results),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AgentScope benchmark pilot.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=None, help="Where to write the results JSON.")
    parser.add_argument("--cases", type=str, default=None, help="Comma-separated case_ids to run (default: all).")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N selected cases.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate dataset structure only; do not execute anything."
    )
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    print(f"Loaded {len(dataset['cases'])} case(s) from {args.dataset}.", file=sys.stderr)

    if args.dry_run:
        print("--dry-run: dataset structure is valid. Nothing executed.", file=sys.stderr)
        return

    case_ids = args.cases.split(",") if args.cases else None
    output = run_benchmark(dataset, case_ids=case_ids, limit=args.limit)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, default=str)
        print(f"Wrote {output['case_count']} result(s) to {args.output}.", file=sys.stderr)
    else:
        json.dump(output, sys.stdout, indent=2, default=str)
        print(file=sys.stdout)


if __name__ == "__main__":
    main()
