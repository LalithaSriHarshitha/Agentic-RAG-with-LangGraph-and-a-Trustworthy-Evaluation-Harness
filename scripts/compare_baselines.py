#!/usr/bin/env python3
"""Compare baseline evaluation results.

Usage:
    # View single results file
    python scripts/compare_baselines.py evaluation_results/latest.json

    # Compare two results files
    python scripts/compare_baselines.py new_results.json old_results.json

    # List recent results
    python scripts/compare_baselines.py --list
"""

import argparse
import json
import sys
from pathlib import Path

# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"


def color_delta(value: float, threshold: float = 0.05) -> str:
    """Color a delta value based on improvement/regression."""
    if value > threshold:
        return f"{GREEN}+{value:.3f}{RESET}"
    elif value < -threshold:
        return f"{RED}{value:.3f}{RESET}"
    else:
        return f"{value:+.3f}"


def format_metric(value) -> str:
    """Format a metric value."""
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def print_config_metrics(config_name: str, metrics: dict, key_metrics: list):
    """Print metrics for a single configuration."""
    print(f"\n{BOLD}{config_name.upper()}{RESET}")
    print("-" * 40)
    for metric in key_metrics:
        val = metrics.get(metric)
        print(f"  {metric:30s} {format_metric(val)}")


def print_comparison(
    baseline_metrics: dict, other_name: str, other_metrics: dict, key_metrics: list
):
    """Print comparison between baseline and another config."""
    print(f"\n{BOLD}{other_name.upper()} vs BASELINE{RESET}")
    print("-" * 60)
    print(f"  {'Metric':30s} {'Baseline':>10s} {other_name:>10s} {'Delta':>12s}")
    print("  " + "-" * 56)

    for metric in key_metrics:
        baseline_val = baseline_metrics.get(metric)
        other_val = other_metrics.get(metric)

        if baseline_val is not None and other_val is not None:
            delta = other_val - baseline_val
            delta_str = color_delta(delta)
            print(f"  {metric:30s} {baseline_val:>10.4f} {other_val:>10.4f} {delta_str:>20s}")
        else:
            print(
                f"  {metric:30s} {format_metric(baseline_val):>10s} {format_metric(other_val):>10s}"
            )


def display_results(results: dict):
    """Display results from a single evaluation file."""
    print("=" * 70)
    print(f"{BOLD}EVALUATION RESULTS{RESET}")
    print("=" * 70)

    if "timestamp" in results:
        print(f"Timestamp: {results['timestamp']}")
    if "total_elapsed_time" in results:
        elapsed = results["total_elapsed_time"]
        print(f"Duration:  {elapsed:.1f}s ({elapsed / 60:.1f} min)")

    configs = results.get("configurations", {})

    # Key metrics to display
    key_metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    workflow_metrics = [
        "retrieval_call_count_avg_calls",
        "graph_step_efficiency_avg_steps",
    ]

    # Display baseline
    if "baseline" in configs:
        baseline_metrics = configs["baseline"].get("metrics", {})
        print_config_metrics("baseline", baseline_metrics, key_metrics + workflow_metrics)

        # Display comparisons with other configs
        for config_name, config_data in configs.items():
            if config_name == "baseline":
                continue
            other_metrics = config_data.get("metrics", {})
            print_comparison(baseline_metrics, config_name, other_metrics, key_metrics)

    # Summary
    summary = results.get("summary", {})
    if summary:
        print(f"\n{BOLD}SUMMARY{RESET}")
        print("-" * 40)
        improvements = summary.get("improvements", [])
        regressions = summary.get("regressions", [])
        stable = summary.get("stable", [])

        if improvements:
            print(f"{GREEN}Improvements:{RESET} {len(improvements)}")
            for item in improvements:
                print(f"  + {item}")
        if regressions:
            print(f"{RED}Regressions:{RESET} {len(regressions)}")
            for item in regressions:
                print(f"  - {item}")
        if stable:
            print(f"Stable: {len(stable)}")


def compare_two_files(new_results: dict, old_results: dict):
    """Compare two evaluation result files."""
    print("=" * 70)
    print(f"{BOLD}COMPARING EVALUATION RUNS{RESET}")
    print("=" * 70)

    new_configs = new_results.get("configurations", {})
    old_configs = old_results.get("configurations", {})

    key_metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    # Compare each config that exists in both
    for config_name in new_configs:
        if config_name not in old_configs:
            continue

        new_metrics = new_configs[config_name].get("metrics", {})
        old_metrics = old_configs[config_name].get("metrics", {})

        print(f"\n{BOLD}{config_name.upper()}: NEW vs OLD{RESET}")
        print("-" * 60)
        print(f"  {'Metric':30s} {'Old':>10s} {'New':>10s} {'Delta':>12s}")
        print("  " + "-" * 56)

        for metric in key_metrics:
            old_val = old_metrics.get(metric)
            new_val = new_metrics.get(metric)

            if old_val is not None and new_val is not None:
                delta = new_val - old_val
                delta_str = color_delta(delta)
                print(f"  {metric:30s} {old_val:>10.4f} {new_val:>10.4f} {delta_str:>20s}")


def list_recent_results(results_dir: Path, count: int = 10):
    """List recent evaluation results."""
    print(f"{BOLD}Recent Evaluation Results{RESET}")
    print("-" * 70)

    files = sorted(results_dir.glob("optional_features_eval_*.json"), reverse=True)[:count]

    if not files:
        print("No evaluation results found.")
        return

    for f in files:
        try:
            with open(f) as fp:
                data = json.load(fp)
            timestamp = data.get("timestamp", "unknown")
            configs = list(data.get("configurations", {}).keys())
            elapsed = data.get("total_elapsed_time", 0)
            print(f"  {f.name}")
            print(
                f"    Time: {timestamp[:19]}  Configs: {', '.join(configs)}  Duration: {elapsed / 60:.1f}m"
            )
        except Exception as e:
            print(f"  {f.name} (error reading: {e})")


def main():
    parser = argparse.ArgumentParser(
        description="Compare baseline evaluation results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("file1", nargs="?", help="Results file to display or compare")
    parser.add_argument("file2", nargs="?", help="Second results file (for comparison)")
    parser.add_argument("--list", "-l", action="store_true", help="List recent results")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    results_dir = project_root / "evaluation_results"

    if args.list:
        list_recent_results(results_dir)
        return

    if not args.file1:
        # Default: show most recent
        files = sorted(results_dir.glob("optional_features_eval_*.json"), reverse=True)
        if not files:
            print("No evaluation results found. Run ./scripts/run_baselines.sh first.")
            sys.exit(1)
        args.file1 = str(files[0])
        print(f"(Using most recent: {files[0].name})\n")

    # Load first file
    file1_path = Path(args.file1)
    if not file1_path.exists():
        # Try in results dir
        file1_path = results_dir / args.file1
    if not file1_path.exists():
        print(f"File not found: {args.file1}")
        sys.exit(1)

    with open(file1_path) as f:
        results1 = json.load(f)

    if args.file2:
        # Compare two files
        file2_path = Path(args.file2)
        if not file2_path.exists():
            file2_path = results_dir / args.file2
        if not file2_path.exists():
            print(f"File not found: {args.file2}")
            sys.exit(1)

        with open(file2_path) as f:
            results2 = json.load(f)

        compare_two_files(results1, results2)
    else:
        # Display single file
        display_results(results1)


if __name__ == "__main__":
    main()
