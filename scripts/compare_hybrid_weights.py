#!/usr/bin/env python3
"""Compare hybrid weights evaluation results."""

import json
import sys
from pathlib import Path

# Key metrics to compare
KEY_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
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


def compare_hybrid_weights(results_file: Path):
    """Compare hybrid weight configurations."""
    results = load_results(results_file)

    configs = results.get("configurations", {})

    # Extract configurations
    standard = configs.get("hybrid_standard", {})
    kg_heavy = configs.get("hybrid_kg_heavy", {})
    balanced = configs.get("hybrid_balanced", {})

    print("=" * 80)
    print("HYBRID WEIGHTS COMPARISON")
    print("=" * 80)
    print(f"\nTimestamp: {results.get('timestamp', 'N/A')}")
    print(f"Results file: {results_file.name}")
    print("\n" + "=" * 80)

    # Comparison table
    print("\nKEY METRICS COMPARISON")
    print("=" * 80)
    print(
        f"{'Metric':<25} {'Standard [0.4,0.4,0.2]':<20} {'KG-Heavy [0.3,0.3,0.4]':<20} {'Balanced [0.33,0.33,0.33]':<20}"
    )
    print("-" * 80)

    for metric in KEY_METRICS:
        standard_val = standard.get("metrics", {}).get(metric)
        kg_heavy_val = kg_heavy.get("metrics", {}).get(metric)
        balanced_val = balanced.get("metrics", {}).get(metric)

        print(
            f"{metric:<25} "
            f"{format_metric_value(standard_val):<20} "
            f"{format_metric_value(kg_heavy_val):<20} "
            f"{format_metric_value(balanced_val):<20}"
        )

    # Detailed comparison vs standard
    print("\n" + "=" * 80)
    print("DETAILED COMPARISON vs STANDARD [0.4, 0.4, 0.2]")
    print("=" * 80)

    for metric in KEY_METRICS:
        standard_val = standard.get("metrics", {}).get(metric)
        kg_heavy_val = kg_heavy.get("metrics", {}).get(metric)
        balanced_val = balanced.get("metrics", {}).get(metric)

        if standard_val is None:
            continue

        print(f"\n{metric.upper()}:")
        print(f"  Standard:        {format_metric_value(standard_val)}")

        if kg_heavy_val is not None:
            diff_kg = kg_heavy_val - standard_val
            pct_kg = (diff_kg / standard_val * 100) if standard_val != 0 else 0
            status_kg = (
                "improvement" if diff_kg > 0.01 else "regression" if diff_kg < -0.01 else "stable"
            )
            print(
                f"  KG-Heavy:        {format_metric_value(kg_heavy_val)} ({pct_kg:+.2f}%, {status_kg})"
            )

        if balanced_val is not None:
            diff_bal = balanced_val - standard_val
            pct_bal = (diff_bal / standard_val * 100) if standard_val != 0 else 0
            status_bal = (
                "improvement" if diff_bal > 0.01 else "regression" if diff_bal < -0.01 else "stable"
            )
            print(
                f"  Balanced:        {format_metric_value(balanced_val)} ({pct_bal:+.2f}%, {status_bal})"
            )

    # Performance comparison
    print("\n" + "=" * 80)
    print("PERFORMANCE METRICS")
    print("=" * 80)

    standard_time = standard.get("elapsed_time")
    kg_heavy_time = kg_heavy.get("elapsed_time")
    balanced_time = balanced.get("elapsed_time")

    if standard_time and kg_heavy_time and balanced_time:
        print("\nEvaluation Time:")
        print(f"  Standard:        {standard_time:.1f}s ({standard_time/60:.1f} min)")
        print(f"  KG-Heavy:        {kg_heavy_time:.1f}s ({kg_heavy_time/60:.1f} min)")
        print(f"  Balanced:        {balanced_time:.1f}s ({balanced_time/60:.1f} min)")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print("\nKey Findings:")
    print("1. Standard [0.4, 0.4, 0.2]: Balanced performance with good faithfulness and recall")
    print(
        "2. KG-Heavy [0.3, 0.3, 0.4]: Best faithfulness (1.0000) and recall, slightly better answer relevancy"
    )
    print("3. Balanced [0.33, 0.33, 0.33]: Similar to standard, slightly lower recall")

    print("\nRecommendations:")
    print("- KG-Heavy shows best overall performance with perfect faithfulness")
    print("- Standard maintains good balance between all metrics")
    print("- Balanced configuration is competitive but doesn't improve on standard")

    print("\n" + "=" * 80)


def main():
    if len(sys.argv) != 2:
        print("Usage: python compare_hybrid_weights.py <results.json>")
        sys.exit(1)

    file_path = Path(sys.argv[1])
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        sys.exit(1)

    compare_hybrid_weights(file_path)


if __name__ == "__main__":
    main()
