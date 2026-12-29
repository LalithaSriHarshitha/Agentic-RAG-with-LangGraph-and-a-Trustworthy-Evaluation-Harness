#!/usr/bin/env python3
"""Evaluate default configuration on MIRAGE.

Dataset: MIRAGE subset (30 examples)
Expected time: 5-10 min
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv  # noqa: E402

from rag_agent.evaluation import (  # noqa: E402
    load_mirage_pool,
    run_single_config,
)

# Load environment
env_test_path = project_root / ".env.test"
if env_test_path.exists():
    load_dotenv(env_test_path, override=True)
else:
    load_dotenv()


# Configuration definitions
CONFIGS = {
    "default": {
        "description": "All features enabled (current default configuration)",
    },
}


def main():
    print("=" * 70)
    print("DEFAULT CONFIGURATION EVALUATION")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")

    # Configuration
    provider = os.getenv("LLM_PROVIDER", "openai")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    num_examples = int(os.getenv("EVAL_EXAMPLES", "30"))
    noise_docs = int(os.getenv("EVAL_NOISE_DOCS", "500"))
    max_workers = int(os.getenv("EVAL_MAX_WORKERS", "4"))
    use_async = os.getenv("EVAL_USE_ASYNC", "false").lower() == "true"

    print(f"Provider: {provider}")
    print(f"Model: {model_name}")
    print(f"Examples: {num_examples}")
    print(f"Noise docs: {noise_docs}")
    print(f"Max workers: {max_workers}")
    print(f"Use async: {use_async}")
    print("=" * 70)

    # Load MIRAGE dataset and build pool
    dataset, pool_docs = load_mirage_pool(num_examples, noise_docs)

    total_start = time.time()

    # Run default configuration
    print("\n" + "=" * 70)
    print("RUNNING DEFAULT CONFIGURATION")
    print("=" * 70)
    result = run_single_config(
        "default",
        CONFIGS["default"],
        pool_docs,
        dataset,
        provider,
        model_name,
        num_examples,
        experiment_prefix="defaults",
        max_workers=max_workers,
        use_async=use_async,
    )

    total_elapsed = time.time() - total_start

    # Check for errors
    if "error" in result:
        print(f"\nERROR: Evaluation failed: {result['error']}")
        return

    # Prepare results for saving
    results_dict = {
        "timestamp": datetime.now().isoformat(),
        "test": "default_configuration",
        "configurations": {
            "default": {
                "metrics": result.get("metrics", {}),
                "experiment_id": result.get("experiment_id"),
                "elapsed_time": result.get("elapsed_time"),
                "description": CONFIGS["default"].get("description"),
            }
        },
        "total_elapsed_time": total_elapsed,
    }

    # Save results
    results_dir = project_root / "evaluation_results"
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = results_dir / f"defaults_eval_{timestamp}.json"

    with open(output_path, "w") as f:
        json.dump(results_dict, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 70)
    print("DEFAULT CONFIGURATION EVALUATION SUMMARY")
    print("=" * 70)
    print(f"\nTotal evaluation time: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    print(f"Experiment ID: {result.get('experiment_id', 'N/A')}")

    metrics = result.get("metrics", {})
    if metrics:
        print("\nMetrics:")
        for metric, value in sorted(metrics.items()):
            if value is not None:
                if isinstance(value, float):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")

    print(f"\nResults saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
