"""Focused regression test for detectors.llm_judge's transcript logic.

Not part of a test framework (none is set up in this project yet — see
tests/__init__.py) -- a plain script using assert, run as a module from
the repo root (so `detectors`/`models` resolve on sys.path):

    python -m tests.test_llm_judge_transcript

Covers the bug where LangGraph's `tools_condition` routing step (control
flow, not an agent response) was picked as the run's "final answer"
whenever it happened to be the chronologically last step. Builds a
synthetic step sequence (no database, no LLM call) so it can run
anywhere, independent of a live Postgres instance or OpenAI key.
"""

from __future__ import annotations

import uuid

from detectors.llm_judge import extract_final_answer
from models import Step


def _make_step(step_index: int, node_name: str, output: str) -> Step:
    """Build a bare, unpersisted Step ORM object for use as test input."""
    return Step(
        step_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        node_name=node_name,
        output=output,
        step_index=step_index,
    )


def test_tools_condition_excluded_from_final_answer() -> None:
    """A trailing tools_condition step must not be treated as the final answer."""
    steps = [
        _make_step(0, "agent", "Alan Turing was born on 23 June 1912."),
        _make_step(1, "tools_condition", "{'output': '__end__'}"),
    ]

    final_answer = extract_final_answer(steps)

    assert "__end__" not in final_answer, (
        f"Routing token leaked into the final answer: {final_answer!r}"
    )
    assert final_answer == "Alan Turing was born on 23 June 1912.", (
        f"Expected the agent's actual response, got: {final_answer!r}"
    )


def test_final_answer_still_works_with_no_routing_step() -> None:
    """Baseline: last step is still used directly when it isn't a routing step."""
    steps = [
        _make_step(0, "tools_condition", "{'output': 'tools'}"),
        _make_step(1, "agent", "The answer is 42."),
    ]

    assert extract_final_answer(steps) == "The answer is 42."


def test_final_answer_empty_when_only_routing_steps() -> None:
    """All-routing traces degrade to "" rather than surfacing a routing token."""
    steps = [
        _make_step(0, "tools_condition", "{'output': 'tools'}"),
        _make_step(1, "tools_condition", "{'output': '__end__'}"),
    ]

    assert extract_final_answer(steps) == ""


def test_final_answer_empty_for_no_steps() -> None:
    """Existing empty-input behavior is preserved."""
    assert extract_final_answer([]) == ""


if __name__ == "__main__":
    test_tools_condition_excluded_from_final_answer()
    test_final_answer_still_works_with_no_routing_step()
    test_final_answer_empty_when_only_routing_steps()
    test_final_answer_empty_for_no_steps()
    print("All tests passed.")
