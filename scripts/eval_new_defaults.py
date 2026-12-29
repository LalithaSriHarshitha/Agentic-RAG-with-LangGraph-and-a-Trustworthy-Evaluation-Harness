#!/usr/bin/env python3
"""Evaluate new default configuration vs minimal baseline on MIRAGE.

Compares:
1. minimal - All features disabled (simple dense retrieval only)
2. new_defaults - All features enabled (HyDE, hybrid, reranking, gap critic, query decomposition)

Goal: Validate that new defaults provide improvements over minimal configuration.
Dataset: MIRAGE subset (30 examples)
Expected time: 20-30 min
"""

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
    compare_results,
    load_mirage_pool,
    print_summary,
    print_verdict,
    run_single_config,
    save_results,
)

# Load environment
env_test_path = project_root / ".env.test"
if env_test_path.exists():
    load_dotenv(env_test_path, override=True)
else:
    load_dotenv()


# Configuration definitions
CONFIGS = {
    "minimal": {
        "description": "All features disabled (simple dense retrieval)",
        "enable_hyde": False,
        "enable_query_decomposition": False,
        "enable_hybrid_retrieval": False,
        "enable_reranking": False,
    },
    "new_defaults": {
        "description": "All features enabled (current defaults)",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
    },
}


def main():
    print("=" * 70)
    print("NEW DEFAULTS EVALUATION")
    print("Comparing: minimal (all off) vs new_defaults (all on)")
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

    results = {}
    total_start = time.time()

    # Run minimal baseline first
    print("\n" + "=" * 70)
    print("CONFIGURATION 1: MINIMAL BASELINE")
    print("=" * 70)
    results["minimal"] = run_single_config(
        "minimal",
        CONFIGS["minimal"],
        pool_docs,
        dataset,
        provider,
        model_name,
        num_examples,
        experiment_prefix="new_defaults",
        max_workers=max_workers,
        use_async=use_async,
    )

    # Run new defaults
    print("\n" + "=" * 70)
    print("CONFIGURATION 2: NEW DEFAULTS (All Features Enabled)")
    print("=" * 70)
    results["new_defaults"] = run_single_config(
        "new_defaults",
        CONFIGS["new_defaults"],
        pool_docs,
        dataset,
        provider,
        model_name,
        num_examples,
        experiment_prefix="new_defaults",
        max_workers=max_workers,
        use_async=use_async,
    )

    total_elapsed = time.time() - total_start

    # Compare results
    comparison = compare_results(results, baseline_key="minimal", test_name="new_defaults")
    comparison["total_elapsed_time"] = total_elapsed

    # Save results
    output_path = save_results(
        comparison,
        project_root / "evaluation_results",
        prefix="new_defaults_eval",
    )

    # Print summary
    print("\n" + "=" * 70)
    print("NEW DEFAULTS EVALUATION SUMMARY")
    print("=" * 70)
    print_summary(comparison, baseline_key="minimal")

    print(f"\nResults saved to: {output_path}")

    # Final verdict
    print_verdict(comparison.get("summary", {}), test_name="NEW DEFAULTS EVALUATION")


if __name__ == "__main__":
    main()
