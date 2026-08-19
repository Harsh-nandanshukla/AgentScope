"""Run-level result aggregator for AgentScope.

Phase 5 scope only: combine the already-computed results from the three
rule-based detectors (loop_detector, budget_detector, schema_detector)
and the LLM judge (llm_judge) into a single run-level passed/score
verdict.

This module does not call any of those detectors itself, does not touch
the database, and does not call an LLM. It is a pure function over the
result dicts those modules already produce — it only consumes their
existing contracts (see each module's docstring for its exact shape)
and never assumes a field exists without defensively checking for it.

Design intent (see CLAUDE.md's two-tier design): the rule-based
detectors and the judge each independently decide whether *they*
observed a problem. This module's only job is to combine those
independent verdicts into one explainable run-level outcome using
fixed, documented weights — no hidden heuristics, no LLM call of its
own.
"""

from __future__ import annotations

import uuid
from typing import Any

# --- Reliability gate -------------------------------------------------
# schema_valid=False (or an unavailable/malformed schema result) means
# the run's own data can't be trusted, so every other signal is
# reported for transparency but does not affect the verdict: the run
# is failed outright with score 0.

# --- Scoring weights ----------------------------------------------------
# Each of the three post-gate signals (loop, budget, judge) independently
# deducts from a 100-point baseline when it fires. Weights are close to
# an equal three-way split (34/33/33) so that any single violation, on
# its own, is enough to drop the score below PASS_THRESHOLD -- one clear
# problem is enough to fail a run; the score's magnitude below the
# threshold then reflects how many problems compounded.
LOOP_PENALTY = 34
BUDGET_PENALTY = 33
JUDGE_PENALTY = 33

MAX_SCORE = 100
MIN_SCORE = 0
PASS_THRESHOLD = 70


def _evaluate_schema_gate(schema_result: dict[str, Any] | None) -> dict[str, Any]:
    """Decide whether the run's data is reliable enough to score at all.

    Fails closed: if the schema result is missing or malformed (not a
    dict, or `schema_valid` isn't a bool), reliability can't be
    confirmed, so the gate is treated as failed rather than assumed
    passed.

    Returns:
        {"passed": bool, "reason": str}
    """
    if not isinstance(schema_result, dict) or not isinstance(
        schema_result.get("schema_valid"), bool
    ):
        return {
            "passed": False,
            "reason": (
                "Schema detector result was unavailable or malformed; "
                "failing closed because run reliability can't be confirmed."
            ),
        }

    if not schema_result["schema_valid"]:
        return {
            "passed": False,
            "reason": schema_result.get("reason", "Schema detector reported schema_valid=False."),
        }

    return {"passed": True, "reason": schema_result.get("reason", "Schema is valid.")}


def _evaluate_bool_signal(
    result: dict[str, Any] | None, flag_key: str, penalty: int
) -> dict[str, Any]:
    """Evaluate a rule-based detector result whose verdict is a single bool flag.

    Used for loop_detector's `loop_detected` and budget_detector's
    `budget_exceeded`. If the result is missing or malformed (not a
    dict, or the flag isn't a bool), the signal is excluded from
    scoring rather than guessed.

    Returns:
        {"available": bool, "triggered": bool | None, "penalty": int, "reason": str}
    """
    if not isinstance(result, dict) or not isinstance(result.get(flag_key), bool):
        return {
            "available": False,
            "triggered": None,
            "penalty": 0,
            "reason": "Result unavailable or malformed; excluded from scoring.",
        }

    triggered = result[flag_key]
    return {
        "available": True,
        "triggered": triggered,
        "penalty": penalty if triggered else 0,
        "reason": result.get("reason", ""),
    }


def _evaluate_judge_signal(judge_result: dict[str, Any] | None, penalty: int) -> dict[str, Any]:
    """Evaluate the LLM judge result, respecting its own unavailable-result contract.

    llm_judge.judge_run() already returns `judge_available=False,
    passed=None` for every failure path (missing run, malformed output,
    API error). This function trusts that contract: judge_available is
    not True, or `passed` isn't a bool, means the judge is excluded from
    scoring -- never treated as a pass or a fail by default.

    Returns:
        {"available": bool, "triggered": bool | None, "penalty": int, "reason": str}
    """
    if not isinstance(judge_result, dict):
        return {
            "available": False,
            "triggered": None,
            "penalty": 0,
            "reason": "Judge result unavailable or malformed; excluded from scoring.",
        }

    if judge_result.get("judge_available") is not True:
        return {
            "available": False,
            "triggered": None,
            "penalty": 0,
            "reason": judge_result.get("reason", "Judge did not produce a verdict."),
        }

    passed = judge_result.get("passed")
    if not isinstance(passed, bool):
        return {
            "available": False,
            "triggered": None,
            "penalty": 0,
            "reason": (
                "Judge reported judge_available=True but returned no valid "
                "passed verdict; excluded from scoring."
            ),
        }

    triggered = not passed
    return {
        "available": True,
        "triggered": triggered,
        "penalty": penalty if triggered else 0,
        "reason": judge_result.get("reason", ""),
    }


def _build_reason(score: int, triggered_names: list[str]) -> str:
    """Build a human-readable explanation for the post-gate score."""
    if triggered_names:
        return f"Score {score}/{MAX_SCORE}: violation(s) from {', '.join(triggered_names)}."
    return f"Score {score}/{MAX_SCORE}: no violations detected among available signals."


def aggregate_run(
    loop_result: dict[str, Any] | None,
    budget_result: dict[str, Any] | None,
    schema_result: dict[str, Any] | None,
    judge_result: dict[str, Any] | None,
    run_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    """Combine detector and judge results into one run-level verdict.

    Takes the already-computed result dicts from detect_loop(),
    check_budget(), check_schema(), and judge_run() -- this function
    does not call any of them, does not query the database, and does
    not call an LLM. It is a deterministic, pure combination of
    whatever results the caller already has.

    Scoring:
        1. Reliability gate: if schema_result is missing/malformed, or
           schema_valid is False, the run fails outright with score 0.
           The other signals are still evaluated and included in the
           output for transparency/debugging, but do not affect the
           verdict -- an unreliable trace can't be trusted regardless
           of what the other checks say.
        2. Otherwise, start at 100 and deduct a fixed weight for each
           signal that fired: LOOP_PENALTY (34) if loop_detected,
           BUDGET_PENALTY (33) if budget_exceeded, JUDGE_PENALTY (33)
           if the judge was available and passed=False. A signal that
           is unavailable or malformed is excluded (no penalty, no
           credit) rather than guessed.
        3. passed = (score >= PASS_THRESHOLD (70)). With these weights,
           any single triggered signal alone is enough to fail the
           threshold.

    Args:
        loop_result: Output of loop_detector.detect_loop(), or None.
        budget_result: Output of budget_detector.check_budget(), or None.
        schema_result: Output of schema_detector.check_schema(), or None.
        judge_result: Output of llm_judge.judge_run(), or None.
        run_id: Optional run identifier, passed through unchanged into
            the output for the caller's convenience (e.g. a future
            FastAPI endpoint serializing this result). Not used in any
            scoring decision.

    Returns:
        {
            "run_id": uuid.UUID | None,
            "passed": bool,
            "score": int,               # 0-100
            "reason": str,
            "schema_gate": {"passed": bool, "reason": str},
            "signals": {
                "loop":   {"available": bool, "triggered": bool | None, "penalty": int, "reason": str},
                "budget": {"available": bool, "triggered": bool | None, "penalty": int, "reason": str},
                "judge":  {"available": bool, "triggered": bool | None, "penalty": int, "reason": str},
            },
            "warnings": list[str],      # unavailable/malformed inputs, noted explicitly
        }
    """
    schema_gate = _evaluate_schema_gate(schema_result)
    loop_signal = _evaluate_bool_signal(loop_result, "loop_detected", LOOP_PENALTY)
    budget_signal = _evaluate_bool_signal(budget_result, "budget_exceeded", BUDGET_PENALTY)
    judge_signal = _evaluate_judge_signal(judge_result, JUDGE_PENALTY)
    signals = {"loop": loop_signal, "budget": budget_signal, "judge": judge_signal}

    warnings = [
        f"{name} signal unavailable: {signal['reason']}"
        for name, signal in signals.items()
        if not signal["available"]
    ]
    if all(not signal["available"] for signal in signals.values()):
        warnings.append(
            "No rule-based or judge signals were available; score reflects "
            "absence of detected issues only, not verified quality."
        )

    if not schema_gate["passed"]:
        return {
            "run_id": run_id,
            "passed": False,
            "score": MIN_SCORE,
            "reason": f"Reliability gate failed: {schema_gate['reason']}",
            "schema_gate": schema_gate,
            "signals": signals,
            "warnings": warnings,
        }

    total_penalty = sum(signal["penalty"] for signal in signals.values())
    score = max(MIN_SCORE, MAX_SCORE - total_penalty)
    passed = score >= PASS_THRESHOLD

    triggered_names = [name for name, signal in signals.items() if signal["triggered"]]

    return {
        "run_id": run_id,
        "passed": passed,
        "score": score,
        "reason": _build_reason(score, triggered_names),
        "schema_gate": schema_gate,
        "signals": signals,
        "warnings": warnings,
    }
