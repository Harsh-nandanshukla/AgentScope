"""Metrics computation for the AgentScope benchmark pilot.

Computes metrics ONLY from (a) benchmark/dataset.json's independent
ground truth and (b) a run_benchmark.py results file -- never from one
AgentScope output compared against another. A field is skipped entirely
(not guessed, not defaulted) whenever its ground-truth value is still
null (see dataset.json's label_status_vocabulary) or the corresponding
run errored out.

Important, code-verified limitation (see benchmark/README.md): the
public /score and /evaluate responses (api/schemas.py: ScoreResponse)
only expose the LLM judge's derived boolean signal (available /
triggered / penalty), not its raw 1-5 dimension scores or
justification -- aggregate_run() discards that detail when it collapses
judge_run()'s output into one boolean signal. This script therefore
cannot compute MAE/Spearman/agreement-within-1-point against the raw
judge dimension scores from recorded benchmark results, only a boolean
comparison (judge's triggered signal vs. a human-derived "should the
judge have triggered" verdict, computed by applying llm_judge.py's own
documented threshold rule to the human's own dimension scores). This is
reported explicitly rather than silently worked around by invoking the
judge a second time (which would score a different, unrecorded LLM call
and would not describe what the benchmarked run actually did).

Run from the repository root:

    python -m benchmark.evaluate_metrics --results benchmark/results/full_pilot.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

BENCHMARK_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BENCHMARK_DIR / "dataset.json"

# Mirrors llm_judge.py's own thresholds exactly, to derive a "should the
# judge have triggered" verdict from human-provided dimension scores.
# NOT a re-implementation of the judge's scoring -- only its published
# pass/fail formula, applied to independently-obtained human numbers.
JUDGE_MIN_INDIVIDUAL_SCORE = 2
JUDGE_PASS_AVERAGE_THRESHOLD = 3.0
JUDGE_DIMENSIONS = ("tool_selection_quality", "reasoning_quality", "answer_quality", "trajectory_score")


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _confusion_counts(pairs: list[tuple[bool, bool]]) -> dict[str, int]:
    """pairs are (ground_truth_positive, predicted_positive)."""
    tp = sum(1 for gt, pred in pairs if gt and pred)
    tn = sum(1 for gt, pred in pairs if not gt and not pred)
    fp = sum(1 for gt, pred in pairs if not gt and pred)
    fn = sum(1 for gt, pred in pairs if gt and not pred)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def binary_metrics(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    """Accuracy/Precision/Recall/F1/confusion matrix over (ground_truth, predicted) pairs.

    Positive class is consistently "a problem is present" for every
    caller of this function (see each *_pairs() function below for how
    each field's raw values are mapped onto that shared polarity).
    Returns None-valued metrics (not zeros) when a denominator would be
    zero, so a metrics consumer can distinguish "0.0" from "undefined".
    """
    if not pairs:
        return {"n": 0, "note": "No cases with both a ground-truth label and a usable AgentScope result."}

    counts = _confusion_counts(pairs)
    tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
    n = len(pairs)

    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None

    return {
        "n": n,
        "confusion_matrix": counts,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def mae(pairs: list[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    return sum(abs(a - b) for a, b in pairs) / len(pairs)


def agreement_within_one(pairs: list[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    return sum(1 for a, b in pairs if abs(a - b) <= 1) / len(pairs)


def spearman_correlation(pairs: list[tuple[float, float]]) -> float | None:
    """Spearman rank correlation with no external dependency (small-n benchmark data)."""
    n = len(pairs)
    if n < 2:
        return None

    def _ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            average_rank = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranks[order[k]] = average_rank
            i = j + 1
        return ranks

    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    rank_x = _ranks(xs)
    rank_y = _ranks(ys)

    mean_rx = sum(rank_x) / n
    mean_ry = sum(rank_y) / n
    cov = sum((rx - mean_rx) * (ry - mean_ry) for rx, ry in zip(rank_x, rank_y))
    var_x = sum((rx - mean_rx) ** 2 for rx in rank_x)
    var_y = sum((ry - mean_ry) ** 2 for ry in rank_y)
    denom = math.sqrt(var_x * var_y)
    return cov / denom if denom > 0 else None


# --- Ground-truth / prediction extraction, per compared field --------------
# Each *_pairs() function returns (ground_truth_problem, predicted_problem)
# tuples, skipping any case where the ground truth is null or the
# AgentScope result is missing/errored -- never substituting a guess.


def _cases_by_id(dataset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["case_id"]: c for c in dataset["cases"]}


def _usable_result(result: dict[str, Any]) -> dict[str, Any] | None:
    if result.get("error"):
        return None
    evaluation = (result.get("agentscope_result") or {}).get("evaluation")
    return evaluation


def loop_pairs(dataset: dict[str, Any], results: list[dict[str, Any]]) -> list[tuple[bool, bool]]:
    cases = _cases_by_id(dataset)
    pairs = []
    for result in results:
        case = cases.get(result["case_id"])
        if case is None:
            continue
        gt = case["ground_truth"].get("loop")
        if gt is None:
            continue
        evaluation = _usable_result(result)
        if evaluation is None:
            continue
        loop_signal = evaluation.get("signals", {}).get("loop", {})
        if not loop_signal.get("available"):
            continue
        pairs.append((bool(gt), bool(loop_signal.get("triggered"))))
    return pairs


def budget_pairs(dataset: dict[str, Any], results: list[dict[str, Any]]) -> list[tuple[bool, bool]]:
    cases = _cases_by_id(dataset)
    pairs = []
    for result in results:
        case = cases.get(result["case_id"])
        if case is None:
            continue
        gt = case["ground_truth"].get("budget")
        if gt is None:
            continue
        evaluation = _usable_result(result)
        if evaluation is None:
            continue
        budget_signal = evaluation.get("signals", {}).get("budget", {})
        if not budget_signal.get("available"):
            continue
        pairs.append((bool(gt), bool(budget_signal.get("triggered"))))
    return pairs


def schema_invalid_pairs(dataset: dict[str, Any], results: list[dict[str, Any]]) -> list[tuple[bool, bool]]:
    """Positive class = schema INVALID (not the raw schema_valid polarity)."""
    cases = _cases_by_id(dataset)
    pairs = []
    for result in results:
        case = cases.get(result["case_id"])
        if case is None:
            continue
        gt_valid = case["ground_truth"].get("schema_valid")
        if gt_valid is None:
            continue
        evaluation = _usable_result(result)
        if evaluation is None:
            continue
        schema_gate = evaluation.get("schema_gate")
        if schema_gate is None:
            continue
        pairs.append((not bool(gt_valid), not bool(schema_gate.get("passed"))))
    return pairs


def should_pass_pairs(dataset: dict[str, Any], results: list[dict[str, Any]]) -> list[tuple[bool, bool]]:
    """Positive class = should FAIL (not the raw should_pass polarity), for the final decision."""
    cases = _cases_by_id(dataset)
    pairs = []
    for result in results:
        case = cases.get(result["case_id"])
        if case is None:
            continue
        gt_pass = case["ground_truth"].get("should_pass")
        if gt_pass is None:
            continue
        evaluation = _usable_result(result)
        if evaluation is None:
            continue
        pairs.append((not bool(gt_pass), not bool(evaluation.get("passed"))))
    return pairs


def _human_judge_should_trigger(quality: dict[str, Any]) -> bool | None:
    """Apply llm_judge.py's own documented verdict formula to human dimension scores.

    Returns None if any required human field is still null (insufficient
    data for this case), never a guessed default.
    """
    scores = [quality.get(dim) for dim in JUDGE_DIMENSIONS]
    flags = [quality.get("contextual_hallucination"), quality.get("faithfulness_violation")]
    if any(v is None for v in scores) or any(v is None for v in flags):
        return None

    if any(s < JUDGE_MIN_INDIVIDUAL_SCORE for s in scores):
        return True
    if flags[0] or flags[1]:
        return True
    average = sum(scores) / len(scores)
    return average < JUDGE_PASS_AVERAGE_THRESHOLD


def judge_triggered_pairs(dataset: dict[str, Any], results: list[dict[str, Any]]) -> list[tuple[bool, bool]]:
    cases = _cases_by_id(dataset)
    pairs = []
    for result in results:
        case = cases.get(result["case_id"])
        if case is None:
            continue
        human_should_trigger = _human_judge_should_trigger(case["ground_truth"].get("quality", {}))
        if human_should_trigger is None:
            continue
        evaluation = _usable_result(result)
        if evaluation is None:
            continue
        judge_signal = evaluation.get("signals", {}).get("judge", {})
        if not judge_signal.get("available"):
            continue
        pairs.append((human_should_trigger, bool(judge_signal.get("triggered"))))
    return pairs


def judge_dimension_score_pairs(dataset: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    """Would compare human dimension scores to the judge's raw scores -- see module
    docstring: the raw scores are not present in recorded results, so this
    always returns empty lists today. Kept as an explicit, named function
    (rather than silently omitted) so the report states why, not just that
    the numbers are missing.
    """
    return {dim: [] for dim in JUDGE_DIMENSIONS}


def compute_all_metrics(dataset: dict[str, Any], results_doc: dict[str, Any]) -> dict[str, Any]:
    results = results_doc["results"]

    metrics: dict[str, Any] = {
        "loop": binary_metrics(loop_pairs(dataset, results)),
        "budget": binary_metrics(budget_pairs(dataset, results)),
        "schema_invalid": binary_metrics(schema_invalid_pairs(dataset, results)),
        "final_should_fail": binary_metrics(should_pass_pairs(dataset, results)),
        "judge_triggered": binary_metrics(judge_triggered_pairs(dataset, results)),
    }

    dimension_pairs = judge_dimension_score_pairs(dataset)
    judge_quality: dict[str, Any] = {}
    for dim, pairs in dimension_pairs.items():
        if not pairs:
            judge_quality[dim] = {
                "n": 0,
                "note": (
                    "Not computable from recorded benchmark results: /score and /evaluate "
                    "(api/schemas.py ScoreResponse) do not expose the judge's raw 1-5 "
                    "dimension scores, only a derived triggered/available boolean. "
                    "See benchmark/README.md's Known Limitations section."
                ),
            }
        else:
            judge_quality[dim] = {
                "n": len(pairs),
                "mae": mae(pairs),
                "spearman": spearman_correlation(pairs),
                "agreement_within_1": agreement_within_one(pairs),
            }
    metrics["judge_dimension_scores"] = judge_quality

    return metrics


def format_summary(metrics: dict[str, Any]) -> str:
    lines = ["AgentScope Benchmark Pilot -- Metrics Summary", "=" * 46]

    for name in ("loop", "budget", "schema_invalid", "final_should_fail", "judge_triggered"):
        m = metrics[name]
        lines.append(f"\n[{name}]")
        if m["n"] == 0:
            lines.append(f"  n=0 -- {m.get('note', 'no comparable cases')}")
            continue
        cm = m["confusion_matrix"]
        lines.append(f"  n={m['n']}  TP={cm['tp']} TN={cm['tn']} FP={cm['fp']} FN={cm['fn']}")

        def _fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3f}"

        lines.append(
            f"  accuracy={_fmt(m['accuracy'])}  "
            f"precision={_fmt(m['precision'])}  "
            f"recall={_fmt(m['recall'])}  "
            f"f1={_fmt(m['f1'])}  "
            f"fpr={_fmt(m['fpr'])}"
        )

    lines.append("\n[judge_dimension_scores]")
    for dim, dim_metrics in metrics["judge_dimension_scores"].items():
        if dim_metrics["n"] == 0:
            lines.append(f"  {dim}: n=0 -- {dim_metrics['note']}")
        else:
            lines.append(
                f"  {dim}: n={dim_metrics['n']} mae={dim_metrics['mae']:.3f} "
                f"spearman={dim_metrics['spearman']:.3f} "
                f"agreement_within_1={dim_metrics['agreement_within_1']:.3f}"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute metrics for an AgentScope benchmark results file.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--results", type=Path, required=True, help="Path to a run_benchmark.py results JSON file.")
    parser.add_argument("--output", type=Path, default=None, help="Where to write the machine-readable metrics JSON.")
    args = parser.parse_args()

    dataset = load_json(args.dataset)
    results_doc = load_json(args.results)

    metrics = compute_all_metrics(dataset, results_doc)
    summary = format_summary(metrics)

    print(summary, file=sys.stderr)

    output_doc = {"source_results_file": str(args.results), "metrics": metrics}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(output_doc, f, indent=2)
        print(f"\nWrote machine-readable metrics to {args.output}.", file=sys.stderr)
    else:
        json.dump(output_doc, sys.stdout, indent=2)
        print(file=sys.stdout)


if __name__ == "__main__":
    main()
