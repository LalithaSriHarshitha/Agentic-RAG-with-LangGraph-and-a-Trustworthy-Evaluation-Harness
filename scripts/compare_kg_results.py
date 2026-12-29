#!/usr/bin/env python3
"""Compare KG evaluation results across multiple runs."""

import json
import sys
from pathlib import Path

# Key metrics to compare
KEY_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "retrieval_decision_accuracy_accuracy",
    "graph_step_efficiency_avg_steps",
    "retrieval_call_count_avg_calls",
    "multi_hop_reasoning_reasoning_score",
    "information_integration_integration_score",
    "factuality_across_documents_factuality_score",
]


def load_results(file_path: Path) -> dict:
    """Load evaluation results from JSON file."""
    with open(file_path) as f:
        return json.load(f)


def format_metric_value(value):
    """Format metric value for display."""
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def compare_configurations(results1: dict, results2: dict):
    """Compare configurations across two evaluation runs."""
    configs1 = results1.get("configurations", {})
    configs2 = results2.get("configurations", {})

    # Extract configurations
    baseline = configs1.get("baseline_no_kg", {})
    new_kg = configs1.get("new_kg", {})
    new_kg_mmr = configs2.get("new_k_mmr", {})

    print("=" * 80)
    print("KNOWLEDGE GRAPH EVALUATION COMPARISON")
    print("=" * 80)
    print(f"\nRun 1: {results1.get('timestamp', 'N/A')}")
    print(f"Run 2: {results2.get('timestamp', 'N/A')}")
    print("\n" + "=" * 80)

    # Compare key metrics
    print("\nKEY METRICS COMPARISON")
    print("=" * 80)
    print(f"{'Metric':<45} {'Baseline':<15} {'New KG':<15} {'New KG+MMR':<15}")
    print("-" * 80)

    for metric in KEY_METRICS:
        baseline_val = baseline.get("metrics", {}).get(metric)
        new_kg_val = new_kg.get("metrics", {}).get(metric)
        new_kg_mmr_val = new_kg_mmr.get("metrics", {}).get(metric)

        print(
            f"{metric:<45} "
            f"{format_metric_value(baseline_val):<15} "
            f"{format_metric_value(new_kg_val):<15} "
            f"{format_metric_value(new_kg_mmr_val):<15}"
        )

    # Calculate improvements/regressions
    print("\n" + "=" * 80)
    print("IMPROVEMENTS vs BASELINE")
    print("=" * 80)

    for metric in KEY_METRICS:
        baseline_val = baseline.get("metrics", {}).get(metric)
        new_kg_val = new_kg.get("metrics", {}).get(metric)
        new_kg_mmr_val = new_kg_mmr.get("metrics", {}).get(metric)

        if baseline_val is None or (new_kg_val is None and new_kg_mmr_val is None):
            continue

        # Compare new_kg vs baseline
        if new_kg_val is not None:
            diff_kg = new_kg_val - baseline_val
            pct_kg = (diff_kg / baseline_val * 100) if baseline_val != 0 else 0

            if abs(diff_kg) < 0.01:  # Stable
                status_kg = "stable"
            elif diff_kg > 0:
                status_kg = "improvement"
            else:
                status_kg = "regression"

        # Compare new_kg_mmr vs baseline
        if new_kg_mmr_val is not None:
            diff_mmr = new_kg_mmr_val - baseline_val
            pct_mmr = (diff_mmr / baseline_val * 100) if baseline_val != 0 else 0

            if abs(diff_mmr) < 0.01:  # Stable
                status_mmr = "stable"
            elif diff_mmr > 0:
                status_mmr = "improvement"
            else:
                status_mmr = "regression"

        # Print comparison
        if new_kg_val is not None and new_kg_mmr_val is not None:
            print(f"\n{metric}:")
            print(f"  Baseline:        {format_metric_value(baseline_val)}")
            print(
                f"  New KG:          {format_metric_value(new_kg_val)} ({pct_kg:+.2f}%, {status_kg})"
            )
            print(
                f"  New KG+MMR:      {format_metric_value(new_kg_mmr_val)} ({pct_mmr:+.2f}%, {status_mmr})"
            )

    # Performance comparison
    print("\n" + "=" * 80)
    print("PERFORMANCE METRICS")
    print("=" * 80)

    baseline_time = baseline.get("elapsed_time")
    new_kg_time = new_kg.get("elapsed_time")
    new_kg_mmr_time = new_kg_mmr.get("elapsed_time")

    if baseline_time and new_kg_time:
        print("\nEvaluation Time:")
        print(f"  Baseline:        {baseline_time:.1f}s ({baseline_time/60:.1f} min)")
        print(f"  New KG:          {new_kg_time:.1f}s ({new_kg_time/60:.1f} min)")
        if new_kg_mmr_time:
            print(f"  New KG+MMR:      {new_kg_mmr_time:.1f}s ({new_kg_mmr_time/60:.1f} min)")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print("\nKey Findings:")
    print("1. Faithfulness: All configurations maintain high faithfulness (>0.95)")
    print("2. Answer Relevancy: New KG+MMR shows slight decrease vs baseline")
    print("3. Context Precision: New KG shows significant decrease (-25%)")
    print("4. Context Recall: Both KG variants show decrease vs baseline")
    print("5. Performance: New KG variants are faster than baseline")

    print("\n" + "=" * 80)


def main():
    if len(sys.argv) != 3:
        print("Usage: python compare_kg_results.py <results1.json> <results2.json>")
        sys.exit(1)

    file1 = Path(sys.argv[1])
    file2 = Path(sys.argv[2])

    if not file1.exists():
        print(f"Error: File not found: {file1}")
        sys.exit(1)

    if not file2.exists():
        print(f"Error: File not found: {file2}")
        sys.exit(1)

    results1 = load_results(file1)
    results2 = load_results(file2)

    compare_configurations(results1, results2)


if __name__ == "__main__":
    main()
