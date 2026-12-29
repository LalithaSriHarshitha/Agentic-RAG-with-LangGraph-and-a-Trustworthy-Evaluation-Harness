#!/usr/bin/env python3
"""Evaluate retrieval method ablation study on MIRAGE.

Compares:
1. kg_only - Knowledge Graph retrieval only (weights: [0.0, 0.0, 1.0])
2. dense_only - Dense vector retrieval only (weights: [0.0, 1.0])
3. bm25_only - BM25 keyword retrieval only (weights: [1.0, 0.0])
4. hybrid_all - Hybrid of all three methods (weights: [0.4, 0.4, 0.2]) - baseline

Goal: Measure the contribution of each retrieval method vs hybrid baseline.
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
    "kg_only": {
        "description": "Knowledge Graph retrieval only",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": True,  # Required for KG retrieval
        "hybrid_weights": [0.0, 0.0, 1.0],  # [BM25, Dense, KG]
        "enable_mmr": False,
    },
    "dense_only": {
        "description": "Dense vector retrieval only",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": False,  # Disabled for simplicity
        "hybrid_weights": [0.0, 1.0],  # [BM25, Dense]
        "enable_mmr": False,
    },
    "bm25_only": {
        "description": "BM25 keyword retrieval only",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": False,  # Disabled for simplicity
        "hybrid_weights": [1.0, 0.0],  # [BM25, Dense]
        "enable_mmr": False,
    },
    "hybrid_all": {
        "description": "Hybrid of all three methods (baseline)",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": True,
        "hybrid_weights": [0.4, 0.4, 0.2],  # [BM25, Dense, KG]
        "enable_mmr": False,
    },
}


def main():
    print("=" * 70)
    print("RETRIEVAL METHOD ABLATION STUDY")
    print("Comparing: KG-only vs Dense-only vs BM25-only vs Hybrid (all three)")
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
    configs_to_run = os.getenv("EVAL_CONFIGS", "kg_only,dense_only,bm25_only,hybrid_all").split(",")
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
            experiment_prefix="retrieval_ablation",
            max_workers=max_workers,
            use_async=use_async,
        )

    total_elapsed = time.time() - total_start

    # Compare results
    comparison = compare_results(results, baseline_key="hybrid_all", test_name="retrieval_ablation")
    comparison["total_elapsed_time"] = total_elapsed

    # Save results
    output_path = save_results(
        comparison,
        project_root / "evaluation_results",
        prefix="retrieval_ablation",
    )

    # Print summary
    print("\n" + "=" * 70)
    print("RETRIEVAL METHOD ABLATION STUDY SUMMARY")
    print("=" * 70)
    print_summary(comparison, baseline_key="hybrid_all", configs_to_show=configs_to_run)

    print(f"\nResults saved to: {output_path}")

    # Final verdict
    print_verdict(comparison.get("summary", {}), test_name="RETRIEVAL ABLATION STUDY")


if __name__ == "__main__":
    main()
