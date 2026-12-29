#!/usr/bin/env python3
"""Compare hybrid retrieval weights: standard vs increased KG weight vs balanced.

Compares:
1. hybrid_standard - Current default weights [0.4, 0.4, 0.2] (BM25, Dense, KG)
2. hybrid_kg_heavy - Increased KG weight [0.3, 0.3, 0.4] (BM25, Dense, KG)
3. hybrid_balanced - Even split [0.33, 0.33, 0.33] (BM25, Dense, KG)

Goal: Measure impact of different weight distributions in hybrid configuration.
Dataset: MIRAGE subset (30 examples by default)
Expected time: 20-35 min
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
    "hybrid_standard": {
        "description": "Standard hybrid weights [0.4, 0.4, 0.2] (BM25, Dense, KG)",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": True,
        "hybrid_weights": [0.4, 0.4, 0.2],  # [BM25, Dense, KG]
        "enable_mmr": False,
    },
    "hybrid_kg_heavy": {
        "description": "Increased KG weight [0.3, 0.3, 0.4] (BM25, Dense, KG)",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": True,
        "hybrid_weights": [0.3, 0.3, 0.4],  # [BM25, Dense, KG]
        "enable_mmr": False,
    },
    "hybrid_balanced": {
        "description": "Even split [0.33, 0.33, 0.33] (BM25, Dense, KG)",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": True,
        "hybrid_weights": [0.33, 0.33, 0.33],  # [BM25, Dense, KG]
        "enable_mmr": False,
    },
}


def main():
    print("=" * 70)
    print("HYBRID WEIGHTS COMPARISON: STANDARD vs KG-HEAVY vs BALANCED")
    print("Comparing: [0.4, 0.4, 0.2] vs [0.3, 0.3, 0.4] vs [0.33, 0.33, 0.33]")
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
    configs_to_run = os.getenv(
        "EVAL_CONFIGS", "hybrid_standard,hybrid_kg_heavy,hybrid_balanced"
    ).split(",")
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
            experiment_prefix="hybrid_weights_kg",
            max_workers=max_workers,
            use_async=use_async,
        )

    total_elapsed = time.time() - total_start

    # Compare results
    comparison = compare_results(
        results, baseline_key="hybrid_standard", test_name="hybrid_weights_kg"
    )
    comparison["total_elapsed_time"] = total_elapsed

    # Save results
    output_path = save_results(
        comparison,
        project_root / "evaluation_results",
        prefix="hybrid_weights_kg",
    )

    # Print summary
    print("\n" + "=" * 70)
    print("HYBRID WEIGHTS COMPARISON SUMMARY")
    print("=" * 70)
    print_summary(comparison, baseline_key="hybrid_standard", configs_to_show=configs_to_run)

    print(f"\nResults saved to: {output_path}")

    # Final verdict
    print_verdict(comparison.get("summary", {}), test_name="HYBRID WEIGHTS KG COMPARISON")


if __name__ == "__main__":
    main()
