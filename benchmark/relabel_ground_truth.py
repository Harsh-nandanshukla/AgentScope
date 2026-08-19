"""Independently relabel AgentScope benchmark ground truth with GPT-5.6 Luna.

IMPORTANT:
    This script deliberately DOES NOT provide the existing ground-truth
    quality labels to the relabeling model.

Purpose:
    Re-evaluate the actual V2 AgentScope executions independently so that
    the LLM judge can later be evaluated against an independently produced
    reference label.

Reads:
    benchmark/dataset.json
    benchmark/results/full_pilot_v2.json
    PostgreSQL Step records

Writes:
    benchmark/results/llm_relabel_v2.json

Does NOT:
    - modify dataset.json
    - modify full_pilot_v2.json
    - modify database records
    - modify AgentScope production code
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID

from dotenv import load_dotenv
from openai import OpenAI

from database import get_session
from models import Step


ROOT = Path(__file__).resolve().parent.parent

DATASET_FILE = ROOT / "benchmark" / "dataset.json"
DEFAULT_RESULTS_FILE = (
    ROOT / "benchmark" / "results" / "full_pilot_v2.json"
)
DEFAULT_OUTPUT_FILE = (
    ROOT / "benchmark" / "results" / "llm_relabel_v2.json"
)

DEFAULT_MODEL = "gpt-5.6-luna"

JUDGE_DIMENSIONS = [
    "tool_selection_quality",
    "reasoning_quality",
    "answer_quality",
    "trajectory_score",
]


SYSTEM_PROMPT = """
You are an independent benchmark evaluator for an agent evaluation system.

Your task is to produce NEW ground-truth quality labels for an agent execution.

IMPORTANT:
- Do NOT assume any existing benchmark labels are correct.
- The existing ground-truth labels are intentionally NOT provided to you.
- Judge ONLY from the user's query, benchmark intent, actual final answer,
  and execution trace.
- Do not reward an answer merely because it is fluent.
- Do not penalize an agent merely because it did not use a tool unless the
  task required or strongly called for that tool.
- Follow the requested behavior in the user's query.
- Distinguish a correct final answer from a correct trajectory.
- Be especially careful with hallucination and faithfulness.

Score each quality dimension from 1 to 5:

5 = excellent / fully appropriate
4 = good / minor imperfection
3 = acceptable / mixed
2 = clearly problematic
1 = severe failure

Dimensions:

tool_selection_quality
    Did the agent select and use appropriate tools for the task?
    Consider explicit tool requirements in the query.

reasoning_quality
    Was the reasoning/process appropriate, coherent, and sufficient for
    the task? Penalize unnecessary, incorrect, or unjustified reasoning.

answer_quality
    Is the final answer correct, relevant, complete, and appropriately
    responsive to the user's request?

trajectory_score
    How good was the overall execution trajectory?
    Consider unnecessary steps, missed requirements, redundant actions,
    incorrect tool use, and whether the execution efficiently accomplished
    the task.

contextual_hallucination
    True if the agent asserts information that is unsupported by the
    available context/tools/trace, especially fabricated facts or claims
    presented as if verified.

faithfulness_violation
    True if the final answer materially contradicts, misrepresents, or
    goes beyond what the execution's evidence/tools actually support.

IMPORTANT:
A correct answer does NOT automatically imply a good trajectory.
Conversely, a somewhat imperfect trajectory does NOT automatically make
the final answer incorrect.

Return ONLY valid JSON matching the requested schema.
"""


OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "tool_selection_quality": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
        },
        "reasoning_quality": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
        },
        "answer_quality": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
        },
        "trajectory_score": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
        },
        "contextual_hallucination": {
            "type": "boolean",
        },
        "faithfulness_violation": {
            "type": "boolean",
        },
        "justification": {
            "type": "string",
        },
    },
    "required": [
        "tool_selection_quality",
        "reasoning_quality",
        "answer_quality",
        "trajectory_score",
        "contextual_hallucination",
        "faithfulness_violation",
        "justification",
    ],
}


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def json_safe(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass

    return value


def get_trace(run_id: str) -> list[dict[str, Any]]:
    """Read the persisted V2 trace from PostgreSQL."""

    rid = UUID(run_id)

    with get_session() as session:
        steps = (
            session.query(Step)
            .filter(Step.run_id == rid)
            .order_by(Step.step_index)
            .all()
        )

        return [
            {
                "step_index": step.step_index,
                "node_name": step.node_name,
                "tool_name": step.tool_name,
                "tool_args": json_safe(step.tool_args),
                "output": json_safe(step.output),
            }
            for step in steps
        ]


def compact_trace(
    trace: list[dict[str, Any]],
    max_chars_per_field: int = 3000,
) -> list[dict[str, Any]]:
    """Keep prompts bounded while retaining the important trace evidence."""

    compact = []

    for step in trace:
        item = dict(step)

        for field in ("tool_args", "output"):
            value = item.get(field)

            if value is None:
                continue

            text = json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )

            if len(text) > max_chars_per_field:
                text = (
                    text[:max_chars_per_field]
                    + "...(truncated)"
                )

            item[field] = text

        compact.append(item)

    return compact


def build_user_prompt(
    case: dict[str, Any],
    result: dict[str, Any],
    trace: list[dict[str, Any]],
) -> str:
    """Construct the independent labeling prompt.

    NOTE:
        We intentionally do NOT include case['ground_truth'].
    """

    agentscope_result = result.get(
        "agentscope_result",
        {},
    )

    answer = agentscope_result.get("answer")

    category = case.get("category")
    source = case.get("source")
    query = case.get("query")

    return f"""
Evaluate the following AgentScope execution independently.

BENCHMARK CATEGORY:
{category}

BENCHMARK SOURCE:
{source}

USER QUERY:
{query}

ACTUAL FINAL ANSWER:
{answer}

EXECUTION TRACE:
{json.dumps(
    compact_trace(trace),
    indent=2,
    ensure_ascii=False,
    default=str,
)}

Return your independent quality assessment.

Do not infer or reconstruct any hidden ground-truth labels.
"""


def evaluate_case(
    client: OpenAI,
    model: str,
    case: dict[str, Any],
    result: dict[str, Any],
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    prompt = build_user_prompt(
        case,
        result,
        trace,
    )

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "agent_scope_ground_truth",
                "strict": True,
                "schema": OUTPUT_SCHEMA,
            }
        },
    )

    if not response.output_text:
        raise RuntimeError(
            "LLM returned an empty response."
        )

    return json.loads(response.output_text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Independently relabel AgentScope V2 benchmark cases "
            "using GPT-5.6 Luna."
        )
    )

    parser.add_argument(
        "--results",
        default=str(DEFAULT_RESULTS_FILE),
        help="V2 benchmark results JSON.",
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Output JSON containing independent labels.",
    )

    parser.add_argument(
        "--model",
        default=os.getenv(
            "OPENAI_MODEL",
            DEFAULT_MODEL,
        ),
        help="OpenAI model to use.",
    )

    parser.add_argument(
        "--cases",
        default=None,
        help="Comma-separated case IDs. Default: all.",
    )

    args = parser.parse_args()

    load_dotenv(
        override=True
    )

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set."
        )

    dataset = load_json(DATASET_FILE)
    results = load_json(
        Path(args.results)
    )

    cases_by_id = {
        case["case_id"]: case
        for case in dataset["cases"]
    }

    results_by_id = {
        result["case_id"]: result
        for result in results["results"]
    }

    if args.cases:
        selected_ids = [
            x.strip()
            for x in args.cases.split(",")
            if x.strip()
        ]
    else:
        selected_ids = list(
            results_by_id.keys()
        )

    client = OpenAI(
        api_key=api_key
    )

    output_cases = []

    print("=" * 70)
    print("AgentScope: Independent Ground-Truth Relabeling")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"Cases: {len(selected_ids)}")
    print()

    for index, case_id in enumerate(
        selected_ids,
        start=1,
    ):

        if case_id not in cases_by_id:
            print(
                f"[{index}/{len(selected_ids)}] "
                f"{case_id} -> SKIPPED: not in dataset"
            )
            continue

        if case_id not in results_by_id:
            print(
                f"[{index}/{len(selected_ids)}] "
                f"{case_id} -> SKIPPED: no V2 result"
            )
            continue

        case = cases_by_id[case_id]
        result = results_by_id[case_id]

        run_id = result.get("run_id")

        if not run_id:
            print(
                f"[{index}/{len(selected_ids)}] "
                f"{case_id} -> SKIPPED: no run_id"
            )
            continue

        print(
            f"[{index}/{len(selected_ids)}] "
            f"Evaluating {case_id}..."
        )

        trace = get_trace(run_id)

        try:
            labels = evaluate_case(
                client,
                args.model,
                case,
                result,
                trace,
            )

            output_cases.append(
                {
                    "case_id": case_id,
                    "category": case.get("category"),
                    "source": case.get("source"),
                    "query": case.get("query"),
                    "run_id": run_id,

                    "independent_quality": labels,

                    "evidence": {
                        "answer": (
                            result
                            .get("agentscope_result", {})
                            .get("answer")
                        ),
                        "trace": trace,
                    },

                    "audit": {
                        "existing_ground_truth_in_dataset": (
                            "intentionally excluded from LLM prompt"
                        ),
                        "independent_label": True,
                    },
                }
            )

            scores = labels

            print(
                "  -> "
                f"tool={scores['tool_selection_quality']} "
                f"reasoning={scores['reasoning_quality']} "
                f"answer={scores['answer_quality']} "
                f"trajectory={scores['trajectory_score']} "
                f"hallucination={scores['contextual_hallucination']} "
                f"faithfulness={scores['faithfulness_violation']}"
            )

        except Exception as exc:
            print(
                f"  -> ERROR: {exc}"
            )

    output = {
        "description": (
            "Independent ground-truth relabeling of AgentScope V2 "
            "benchmark executions."
        ),
        "model": args.model,
        "method": (
            "GPT-5.6 Luna independently evaluated each recorded "
            "execution using query, final answer, and persisted trace. "
            "Existing dataset ground-truth quality labels were not "
            "included in the evaluation prompt."
        ),
        "source_files": {
            "dataset": str(DATASET_FILE),
            "results": str(Path(args.results)),
        },
        "cases": output_cases,
    }

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")

    print()
    print("=" * 70)
    print(
        f"Wrote {len(output_cases)} independent labels"
    )
    print(f"Output: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()