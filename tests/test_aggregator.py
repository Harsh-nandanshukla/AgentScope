"""Focused verification test for detectors.aggregator.aggregate_run().

Not part of a test framework (none is set up in this project yet — see
tests/__init__.py) -- a plain script using assert, run as a module from
the repo root (so `detectors` resolves on sys.path):

    python -m tests.test_aggregator

Exercises aggregate_run() with synthetic detector/judge result dicts
only -- no database, no LLM call -- matching the module's own contract
of being a pure function over already-computed results.
"""

from __future__ import annotations

from detectors.aggregator import aggregate_run

# --- Synthetic building blocks, one per detector/judge contract. ---
LOOP_CLEAN = {"loop_detected": False, "reason": "No repeated execution pattern found."}
LOOP_DETECTED = {"loop_detected": True, "reason": "Detected a loop."}

BUDGET_OK = {"budget_exceeded": False, "reason": "Run is within budget."}
BUDGET_EXCEEDED = {"budget_exceeded": True, "reason": "Budget exceeded."}

SCHEMA_VALID = {"schema_valid": True, "reason": "No schema issues found.", "issues": []}
SCHEMA_INVALID = {"schema_valid": False, "reason": "Found 1 schema issue(s).", "issues": ["x"]}

JUDGE_PASSED = {"judge_available": True, "passed": True, "reason": "Average score meets threshold."}
JUDGE_FAILED = {"judge_available": True, "passed": False, "reason": "Faithfulness violation."}
JUDGE_UNAVAILABLE = {"judge_available": False, "passed": None, "reason": "LLM judge call failed."}


def test_all_healthy_passes() -> None:
    r = aggregate_run(LOOP_CLEAN, BUDGET_OK, SCHEMA_VALID, JUDGE_PASSED)
    assert r["passed"] is True
    assert r["score"] == 100
    assert r["signals"]["loop"]["triggered"] is False
    assert r["signals"]["budget"]["triggered"] is False
    assert r["signals"]["judge"]["triggered"] is False
    assert r["warnings"] == []


def test_loop_detected_fails() -> None:
    r = aggregate_run(LOOP_DETECTED, BUDGET_OK, SCHEMA_VALID, JUDGE_PASSED)
    assert r["passed"] is False
    assert r["score"] == 100 - 34
    assert r["signals"]["loop"]["triggered"] is True
    assert r["signals"]["loop"]["penalty"] == 34


def test_budget_exceeded_fails() -> None:
    r = aggregate_run(LOOP_CLEAN, BUDGET_EXCEEDED, SCHEMA_VALID, JUDGE_PASSED)
    assert r["passed"] is False
    assert r["score"] == 100 - 33
    assert r["signals"]["budget"]["triggered"] is True
    assert r["signals"]["budget"]["penalty"] == 33


def test_schema_invalid_fails_via_reliability_gate() -> None:
    """schema_valid=False must fail the run outright (score 0), regardless
    of what the other three signals say -- it's a reliability gate, not
    a weighted penalty like loop/budget/judge."""
    r = aggregate_run(LOOP_CLEAN, BUDGET_OK, SCHEMA_INVALID, JUDGE_PASSED)
    assert r["passed"] is False
    assert r["score"] == 0
    assert r["schema_gate"]["passed"] is False
    # Other signals are still evaluated/reported for transparency...
    assert r["signals"]["loop"]["available"] is True
    # ...but do not change the verdict.
    assert "Reliability gate failed" in r["reason"]


def test_judge_failed_fails() -> None:
    r = aggregate_run(LOOP_CLEAN, BUDGET_OK, SCHEMA_VALID, JUDGE_FAILED)
    assert r["passed"] is False
    assert r["score"] == 100 - 33
    assert r["signals"]["judge"]["triggered"] is True


def test_multiple_violations_compound_to_zero() -> None:
    """Loop + budget + judge all firing at once must compound (34+33+33=100),
    landing exactly at score 0 via cumulative penalties -- distinct from
    the schema-gate's score-0 path, which short-circuits before any
    penalty math happens at all."""
    r = aggregate_run(LOOP_DETECTED, BUDGET_EXCEEDED, SCHEMA_VALID, JUDGE_FAILED)
    assert r["passed"] is False
    assert r["score"] == 0
    assert r["schema_gate"]["passed"] is True  # gate itself passed; penalties did the rest
    assert r["signals"]["loop"]["triggered"] is True
    assert r["signals"]["budget"]["triggered"] is True
    assert r["signals"]["judge"]["triggered"] is True


def test_judge_unavailable_is_excluded_not_guessed() -> None:
    """An unavailable judge must not be treated as a pass or a fail --
    it's excluded from scoring entirely (per llm_judge.py's own
    judge_available=False/passed=None fail-safe contract), with the gap
    surfaced via `warnings` rather than silently defaulting either way."""
    r = aggregate_run(LOOP_CLEAN, BUDGET_OK, SCHEMA_VALID, JUDGE_UNAVAILABLE)
    assert r["signals"]["judge"]["available"] is False
    assert r["signals"]["judge"]["triggered"] is None
    assert r["signals"]["judge"]["penalty"] == 0
    assert any("judge" in w for w in r["warnings"])
    # With the other two signals clean and judge excluded (not penalized),
    # the run still passes on what *was* available.
    assert r["passed"] is True
    assert r["score"] == 100


def test_individual_signals_and_gate_are_preserved_in_output() -> None:
    """The run-level result must expose each component's own verdict,
    not just the final passed/score."""
    r = aggregate_run(LOOP_CLEAN, BUDGET_OK, SCHEMA_VALID, JUDGE_PASSED)
    assert set(r.keys()) == {"run_id", "passed", "score", "reason", "schema_gate", "signals", "warnings"}
    assert set(r["signals"].keys()) == {"loop", "budget", "judge"}
    for signal in r["signals"].values():
        assert set(signal.keys()) == {"available", "triggered", "penalty", "reason"}


def test_malformed_inputs_fail_closed_and_do_not_crash() -> None:
    """None/malformed detector results must never raise or be guessed at."""
    r = aggregate_run(None, None, None, None)
    assert r["passed"] is False
    assert r["score"] == 0

    r = aggregate_run({"loop_detected": "not-a-bool"}, BUDGET_OK, SCHEMA_VALID, JUDGE_PASSED)
    assert r["signals"]["loop"]["available"] is False
    assert r["passed"] is True  # excluded, not penalized


if __name__ == "__main__":
    test_all_healthy_passes()
    test_loop_detected_fails()
    test_budget_exceeded_fails()
    test_schema_invalid_fails_via_reliability_gate()
    test_judge_failed_fails()
    test_multiple_violations_compound_to_zero()
    test_judge_unavailable_is_excluded_not_guessed()
    test_individual_signals_and_gate_are_preserved_in_output()
    test_malformed_inputs_fail_closed_and_do_not_crash()
    print("All tests passed.")
