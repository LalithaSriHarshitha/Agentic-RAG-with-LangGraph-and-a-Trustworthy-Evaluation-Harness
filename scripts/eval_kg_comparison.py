#!/usr/bin/env python3
"""Evaluate Knowledge Graph implementations on MIRAGE.

Compares:
1. baseline_no_kg - No Knowledge Graph (baseline)
2. new_kg - Enhanced domain-agnostic KG (new default)

Goal: Measure improvement from the new enhanced KG implementation.
Dataset: MIRAGE subset (30 examples by default)
Expected time: 20-40 min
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
    "baseline_no_kg": {
        "description": "No Knowledge Graph (baseline)",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": False,
        "enable_mmr": False,
    },
    "new_kg": {
        "description": "Enhanced domain-agnostic KG (new implementation)",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": True,
        "enable_mmr": False,
    },
    "new_k_mmr": {
        "description": "Enhanced domain-agnostic KG (new implementation) with MMR",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": True,
        "enable_mmr": True,
        "mmr_lambda": 0.5,
    },
}


def main():
    print("=" * 70)
    print("KNOWLEDGE GRAPH COMPARISON EVALUATION")
    print("Comparing: baseline (no KG) vs enhanced domain-agnostic KG")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")

    # Configuration
    provider = os.getenv("LLM_PROVIDER", "openai")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    num_examples = int(os.getenv("EVAL_EXAMPLES", "30"))
    noise_docs = int(os.getenv("EVAL_NOISE_DOCS", "500"))
    max_workers = int(os.getenv("EVAL_MAX_WORKERS", "4"))
    use_async = os.getenv("EVAL_USE_ASYNC", "false").lower() == "true"

    # Check which configs to run (can override with env var)
    configs_to_run = os.getenv("EVAL_CONFIGS", "baseline_no_kg,new_kg").split(",")
    configs_to_run = [c.strip() for c in configs_to_run if c.strip() in CONFIGS]

    print(f"Provider: {provider}")
    print(f"Model: {model_name}")
    print(f"Examples: {num_examples}")
    print(f"Noise docs: {noise_docs}")
    print(f"Max workers: {max_workers}")
    print(f"Use async: {use_async}")
    print(f"Configurations: {', '.join(configs_to_run)}")
    print("=" * 70)

    # Load MIRAGE dataset and build pool
    dataset, pool_docs = load_mirage_pool(num_examples, noise_docs)

    results = {}
    total_start = time.time()

    # Run each configuration
    for i, config_name in enumerate(configs_to_run):
        print(f"\n{'=' * 70}")
        print(f"CONFIGURATION {i + 1}/{len(configs_to_run)}: {config_name.upper()}")
        print("=" * 70)
        results[config_name] = run_single_config(
            config_name,
            CONFIGS[config_name],
            pool_docs,
            dataset,
            provider,
            model_name,
            num_examples,
            experiment_prefix="kg_comparison",
            max_workers=max_workers,
            use_async=use_async,
        )

    total_elapsed = time.time() - total_start

    # Compare results
    comparison = compare_results(results, baseline_key="baseline_no_kg", test_name="kg_comparison")
    comparison["total_elapsed_time"] = total_elapsed

    # Save results
    output_path = save_results(
        comparison,
        project_root / "evaluation_results",
        prefix="kg_comparison",
    )

    # Print summary
    print("\n" + "=" * 70)
    print("KNOWLEDGE GRAPH COMPARISON SUMMARY")
    print("=" * 70)
    print_summary(comparison, baseline_key="baseline_no_kg", configs_to_show=configs_to_run)

    print(f"\nResults saved to: {output_path}")

    # Final verdict
    print_verdict(comparison.get("summary", {}), test_name="KG COMPARISON EVALUATION")


if __name__ == "__main__":
    main()
