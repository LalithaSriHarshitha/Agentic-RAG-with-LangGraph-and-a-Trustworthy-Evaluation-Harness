#!/usr/bin/env python3
"""Generate a report from experiment results."""

import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_agent.evaluation.tracking.experiment_tracker import ExperimentTracker  # noqa: E402


def generate_report(experiment_file: Path):
    """Generate a report from an experiment file.

    Args:
        experiment_file: Path to experiment JSON file.
    """
    with open(experiment_file) as f:
        experiment = json.load(f)

    print("=" * 70)
    print("EXPERIMENT REPORT")
    print("=" * 70)
    print()
    print(f"Experiment Name: {experiment['experiment_name']}")
    print(f"Experiment ID: {experiment['experiment_id']}")
    print(f"Start Time: {experiment['start_time']}")
    print(f"End Time: {experiment['end_time']}")
    print(f"Number of Queries: {experiment['num_queries']}")
    print()
    print("Configuration:")
    for key, value in experiment.get("config", {}).items():
        print(f"  {key}: {value}")
    print()

    if experiment.get("metrics"):
        print("Metrics:")
        for metric_name, score in experiment["metrics"].items():
            if isinstance(score, int | float):
                print(f"  {metric_name}: {score:.4f}")
            else:
                print(f"  {metric_name}: {score}")
        print()
    else:
        print("Metrics: Not available")
        print()

    print("Query Results:")
    print("-" * 70)
    for i, result in enumerate(experiment.get("results", []), 1):
        print(f"\nQuery {i}:")
        print(f"  Question: {result['question']}")
        print(
            f"  Answer: {result['answer'][:100]}..."
            if len(result["answer"]) > 100
            else f"  Answer: {result['answer']}"
        )
        if result.get("ground_truth"):
            print(
                f"  Ground Truth: {result['ground_truth'][:100]}..."
                if len(result["ground_truth"]) > 100
                else f"  Ground Truth: {result['ground_truth']}"
            )
        print(f"  Contexts Retrieved: {len(result.get('contexts', []))}")
    print()
    print("=" * 70)


def main():
    """Main function."""
    if len(sys.argv) < 2:
        # List all experiments
        tracker = ExperimentTracker()
        try:
            experiments = tracker.list_experiments()
        except Exception as e:
            print(f"Error listing experiments: {e}")
            print("This may occur if experiment files are corrupted or in an old format.")
            print()
            print("Usage: python scripts/generate_report.py <experiment_id>")
            print("   or: python scripts/generate_report.py <experiment_file>")
            return

        if not experiments:
            print("No experiments found.")
            print()
            print("Usage: python scripts/generate_report.py <experiment_id>")
            print("   or: python scripts/generate_report.py <experiment_file>")
            return

        print("Available experiments:")
        for exp in experiments:
            exp_id = exp.get("experiment_id", "unknown")
            exp_name = exp.get("experiment_name", "unknown")
            num_queries = exp.get("num_queries", 0)
            print(
                f"  {exp_name} ({exp_id[:8] if len(exp_id) >= 8 else exp_id}) - {num_queries} queries"
            )
        print()
        print("Usage: python scripts/generate_report.py <experiment_id>")
        print("   or: python scripts/generate_report.py <experiment_file>")
        return

    arg = sys.argv[1]

    # Check if it's a file path
    if Path(arg).exists():
        experiment_file = Path(arg)
    else:
        # Try to find by experiment ID
        tracker = ExperimentTracker()
        experiment = tracker.load_experiment(arg)
        if experiment:
            # Find the file
            for filepath in tracker.results_dir.glob(f"*_{arg[:8]}.json"):
                experiment_file = filepath
                break
        else:
            print(f"Experiment not found: {arg}")
            return

    generate_report(experiment_file)


if __name__ == "__main__":
    main()
