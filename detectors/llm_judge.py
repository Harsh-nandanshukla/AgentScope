"""LLM-judge evaluator for AgentScope.

Phase 4 scope only: read-only analysis of Run/Step records already
ingested into Postgres (via ingest.py), scored qualitatively by
GPT-4o-mini against a fixed rubric. No database writes, no LangSmith
calls, no Phase 5 aggregation with the rule-based detectors.

Design intent (see CLAUDE.md's two-tier design): the rule-based
detectors in this package are the fast, fully-deterministic first tier.
This module is the second tier, used only for the qualities that can't
be checked by rules — tool selection/reasoning quality, contextual
hallucination (schema-valid but wrong-for-context tool calls), and
faithfulness of the final answer to search results. To keep it as
deterministic and safe as it can be given that constraint:

- The LLM is only ever asked for qualitative judgments (bounded 1-5
  scores, boolean flags, a short justification) via a strict structured
  output schema (`JudgeScores`).
- All parsing, bounds-clamping, and the pass/fail decision are done in
  plain Python, not by the LLM — the model never returns a "passed"
  field.
- Every failure path (run/steps missing, malformed LLM output, API
  error) returns the same structured shape with `judge_available=False`
  and `passed=None` instead of raising or guessing a verdict.
"""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select

from agent.config import settings
from database import get_session
from models import Run, Step

# --- Rubric bounds and pass/fail thresholds. Plain constants, kept local
# to this file rather than added to agent/config.py. ---
MIN_SCORE = 1
MAX_SCORE = 5
MIN_INDIVIDUAL_SCORE = 2  # any dimension scoring below this fails the run outright
PASS_AVERAGE_THRESHOLD = 3.0  # average of the four dimensions must meet this to pass

# Truncation guardrail so a single run's transcript can't blow up the
# judge prompt (and cost/latency) unboundedly.
MAX_FIELD_CHARS = 500

# Node names LangGraph uses for control-flow/routing rather than an actual
# agent or LLM response. A conditional-edge function's job is to decide
# which node runs next (e.g. "call a tool" vs. "end the graph") -- its
# output is a routing token (a next-node name, or the graph's END
# sentinel), never agent-generated content, so it must never be treated
# as a candidate final answer even when it happens to be the
# chronologically last step. `tools_condition` is LangGraph's own
# prebuilt conditional edge (`langgraph.prebuilt.tools_condition`, wired
# in agent/graph.py) -- not specific to any one run. If future graph
# changes add other routing/control-flow nodes (custom conditional
# edges), their node names should be added here too.
ROUTING_NODE_NAMES = {"tools_condition"}

JUDGE_SYSTEM_PROMPT = """You are a strict evaluator of AI agent execution traces.

You will be shown the ordered sequence of steps (nodes and tool calls) an \
agent took while answering a user request, plus its final answer. Score the \
run against exactly these four criteria, each on a 1-5 integer scale:

- tool_selection_quality: How well-matched were the tools/actions chosen to \
what the task actually needed at each step? 1 = consistently wrong or \
unnecessary tools, 5 = tools were well-matched throughout.
- reasoning_quality: How coherent and logically progressive was the \
step-by-step process toward the goal? 1 = incoherent or circular, 5 = clear, \
efficient reasoning.
- answer_quality: How correct and complete is the final answer relative to \
the user's request? 1 = incorrect or irrelevant, 5 = accurate and complete.
- trajectory_score: How efficient was the run overall, i.e. the absence of \
redundant or wasted steps? 1 = highly redundant/wasteful, 5 = no wasted steps.

Also set two boolean flags:
- contextual_hallucination: true if any tool call, while structurally valid, \
was the wrong tool or wrong arguments for what the situation actually called \
for (e.g. searching Wikipedia for a live/current-events question, or a \
calculator call whose expression doesn't match the numbers under discussion).
- faithfulness_violation: true if the final answer contains claims that are \
not supported by, or contradict, the search tool results shown in the trace.

Only use the transcript given to you. Do not use outside knowledge to judge \
answer correctness beyond what the transcript itself supports. Provide a \
short, specific justification citing step numbers."""


class JudgeScores(BaseModel):
    """Strict structured-output schema the LLM must fill in.

    Score bounds are declared here for the LLM's benefit, but are not
    trusted blindly — `_clamp_score` re-enforces them in code after parsing.
    """

    tool_selection_quality: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    reasoning_quality: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    answer_quality: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    trajectory_score: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    contextual_hallucination: bool
    faithfulness_violation: bool
    justification: str = Field(max_length=1000)


def load_run_and_steps(run_id: uuid.UUID) -> tuple[Run | None, list[Step]]:
    """Load a Run (if it exists) and its Steps, ordered by step_index.

    Args:
        run_id: The run to load.

    Returns:
        (run, steps) — run is None if no such run exists. Steps with a
        NULL step_index are excluded, since trace order can't be
        determined for them.
    """
    with get_session() as session:
        run = session.get(Run, run_id)
        stmt = (
            select(Step)
            .where(Step.run_id == run_id, Step.step_index.is_not(None))
            .order_by(Step.step_index)
        )
        steps = list(session.scalars(stmt))
    return run, steps


def _truncate(value: Any, max_chars: int = MAX_FIELD_CHARS) -> str:
    """Render a field as a bounded-length string for prompt inclusion."""
    text = "" if value is None else str(value)
    if len(text) > max_chars:
        return text[:max_chars] + "...(truncated)"
    return text


def _format_step(step: Step) -> str:
    """Render one step as a single transcript line."""
    tool = step.tool_name or "-"
    args = _truncate(step.tool_args) if step.tool_args is not None else "-"
    output = _truncate(step.output) if step.output is not None else "-"
    return (
        f"[{step.step_index}] node={step.node_name or 'unknown'} "
        f"tool={tool} args={args} output={output}"
    )


def build_transcript(steps: list[Step]) -> str:
    """Render a run's ordered steps into a plain-text transcript for the prompt."""
    return "\n".join(_format_step(step) for step in steps)


def _is_routing_step(step: Step) -> bool:
    """Return True if a step is graph control-flow/routing, not a candidate answer.

    See ROUTING_NODE_NAMES for why: these steps decide which edge the
    graph takes next, they don't produce agent/LLM content.
    """
    return step.node_name in ROUTING_NODE_NAMES


def extract_final_answer(steps: list[Step]) -> str:
    """Return the last non-routing step's output as the run's final answer.

    Walks steps backward from the end of execution order and returns the
    output of the first one that isn't control-flow/routing metadata
    (see ROUTING_NODE_NAMES) -- e.g. LangGraph's tools_condition, whose
    output is just a routing token like the graph's END sentinel, not an
    actual agent response. This is still a simple heuristic (last
    qualifying step in execution order), not a semantic parse of the
    LangGraph trace — sufficient for the Phase 4 baseline judge.
    """
    for step in reversed(steps):
        if _is_routing_step(step):
            continue
        return _truncate(step.output, max_chars=2000) if step.output is not None else ""
    return ""


def build_judge_prompt(run: Run, steps: list[Step]) -> str:
    """Compose the user-turn prompt describing one run for the judge to score."""
    return (
        f"Agent: {run.agent_name or 'unknown'}\n"
        f"Status: {run.status or 'unknown'}\n\n"
        f"Transcript:\n{build_transcript(steps)}\n\n"
        f"Final answer:\n{extract_final_answer(steps)}"
    )


def _clamp_score(value: int) -> int:
    """Defensively re-enforce the rubric's score bounds in code."""
    return max(MIN_SCORE, min(MAX_SCORE, value))


def _get_judge_llm():
    """Build the structured-output judge LLM.

    Reuses the same GPT-4o-mini model configured for the test agent
    (`settings.agent_model`) per CLAUDE.md/DECISIONS.md — this project
    uses one model for both roles, not a separately configured judge
    model. temperature=0 to keep scoring as deterministic as an LLM
    call can be.
    """
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=settings.agent_model, api_key=settings.openai_api_key, temperature=0)
    return llm.with_structured_output(JudgeScores)


def _compute_verdict(scores: JudgeScores) -> tuple[bool, str]:
    """Decide pass/fail from bounded, clamped scores — decision logic lives in code.

    A run passes only if every dimension clears MIN_INDIVIDUAL_SCORE, the
    average clears PASS_AVERAGE_THRESHOLD, and neither flag was raised.
    """
    dimensions = {
        "tool_selection_quality": _clamp_score(scores.tool_selection_quality),
        "reasoning_quality": _clamp_score(scores.reasoning_quality),
        "answer_quality": _clamp_score(scores.answer_quality),
        "trajectory_score": _clamp_score(scores.trajectory_score),
    }
    average = sum(dimensions.values()) / len(dimensions)
    below_minimum = [name for name, value in dimensions.items() if value < MIN_INDIVIDUAL_SCORE]

    if below_minimum:
        return False, f"Dimension(s) below minimum score: {', '.join(below_minimum)}."
    if scores.contextual_hallucination:
        return False, "Judge flagged a contextual hallucination (wrong tool/args for context)."
    if scores.faithfulness_violation:
        return False, "Judge flagged a faithfulness violation (unsupported final answer)."
    if average < PASS_AVERAGE_THRESHOLD:
        return False, f"Average score {average:.2f} is below the {PASS_AVERAGE_THRESHOLD} threshold."
    return True, f"Average score {average:.2f} meets the {PASS_AVERAGE_THRESHOLD} threshold."


def _unavailable_result(reason: str, step_count: int) -> dict[str, Any]:
    """Build the fail-safe result shape used whenever the judge can't produce a verdict."""
    return {
        "judge_available": False,
        "passed": None,
        "reason": reason,
        "scores": None,
        "contextual_hallucination": None,
        "faithfulness_violation": None,
        "justification": None,
        "step_count": step_count,
    }


def judge_run(run_id: uuid.UUID) -> dict[str, Any]:
    """Score one run against the fixed rubric using GPT-4o-mini.

    Never raises: every failure path (missing run, no steps, malformed
    LLM output, API/network error) returns the same structured shape
    with `judge_available=False` and `passed=None` rather than
    inventing a result.

    Args:
        run_id: The run to evaluate.

    Returns:
        {
            "judge_available": bool,
            "passed": bool | None,
            "reason": str,
            "scores": {
                "tool_selection_quality": int,
                "reasoning_quality": int,
                "answer_quality": int,
                "trajectory_score": int,
            } | None,
            "contextual_hallucination": bool | None,
            "faithfulness_violation": bool | None,
            "justification": str | None,
            "step_count": int,
        }
    """
    run, steps = load_run_and_steps(run_id)

    if run is None:
        return _unavailable_result(f"No run found with run_id={run_id}.", 0)
    if not steps:
        return _unavailable_result("Run has no steps to evaluate.", 0)

    prompt = build_judge_prompt(run, steps)

    try:
        judge_llm = _get_judge_llm()
        raw_result = judge_llm.invoke(
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )
    except Exception as exc:  # network errors, API errors, rate limits, etc.
        return _unavailable_result(f"LLM judge call failed: {exc}", len(steps))

    if not isinstance(raw_result, JudgeScores):
        # with_structured_output should already guarantee this, but a
        # provider/library change could still hand back something else.
        try:
            scores = JudgeScores.model_validate(raw_result)
        except (ValidationError, TypeError) as exc:
            return _unavailable_result(f"Judge returned malformed output: {exc}", len(steps))
    else:
        scores = raw_result

    passed, verdict_reason = _compute_verdict(scores)

    return {
        "judge_available": True,
        "passed": passed,
        "reason": verdict_reason,
        "scores": {
            "tool_selection_quality": _clamp_score(scores.tool_selection_quality),
            "reasoning_quality": _clamp_score(scores.reasoning_quality),
            "answer_quality": _clamp_score(scores.answer_quality),
            "trajectory_score": _clamp_score(scores.trajectory_score),
        },
        "contextual_hallucination": scores.contextual_hallucination,
        "faithfulness_violation": scores.faithfulness_violation,
        "justification": scores.justification,
        "step_count": len(steps),
    }
