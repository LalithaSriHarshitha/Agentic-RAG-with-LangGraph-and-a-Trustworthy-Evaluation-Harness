#!/usr/bin/env python3
"""Evaluate Naive RAG vs RAG Agent on MIRAGE.

Compares:
1. naive_rag - Simple retrieval + generation (baseline for comparison)
2. rag_agent - Full agentic RAG with default features
3. rag_agent_kg - Full agent + Knowledge Graph

Goal: Measure improvement of agentic RAG over naive RAG baseline.
Dataset: MIRAGE subset (30 examples)
Expected time: ~20-30 min with async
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
    "naive_rag": {
        "description": "Naive RAG - simple retrieval + generation only",
        "enable_hyde": False,
        "enable_query_decomposition": False,
        "max_retrieval_attempts": 1,
        "enable_hybrid_retrieval": False,
        "enable_reranking": False,
        "enable_knowledge_graph": False,
        "enable_mmr": False,
    },
    "rag_agent": {
        "description": "Full RAG Agent - agentic workflow with all defaults",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "max_retrieval_attempts": 2,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": False,
        "enable_mmr": False,
    },
    "rag_agent_kg": {
        "description": "RAG Agent + Knowledge Graph",
        "enable_hyde": True,
        "enable_query_decomposition": True,
        "max_retrieval_attempts": 2,
        "enable_hybrid_retrieval": True,
        "enable_reranking": True,
        "enable_knowledge_graph": True,
        "enable_mmr": False,
    },
}


def main():
    print("=" * 70)
    print("NAIVE RAG VS RAG AGENT EVALUATION")
    print("Comparing: naive_rag vs rag_agent vs rag_agent_kg")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")

    # Configuration
    provider = os.getenv("LLM_PROVIDER", "openai")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    num_examples = int(os.getenv("EVAL_EXAMPLES", "30"))
    noise_docs = int(os.getenv("EVAL_NOISE_DOCS", "500"))
    max_workers = int(os.getenv("EVAL_MAX_WORKERS", "4"))
    use_async = os.getenv("EVAL_USE_ASYNC", "true").lower() == "true"

    # Check which configs to run (can override with env var)
    configs_to_run = os.getenv("EVAL_CONFIGS", "naive_rag,rag_agent,rag_agent_kg").split(",")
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
        print(f"Description: {CONFIGS[config_name]['description']}")
        print("=" * 70)
        results[config_name] = run_single_config(
            config_name,
            CONFIGS[config_name],
            pool_docs,
            dataset,
            provider,
            model_name,
            num_examples,
            experiment_prefix="naive_vs_agent",
            max_workers=max_workers,
            use_async=use_async,
        )

    total_elapsed = time.time() - total_start

    # Compare results
    comparison = compare_results(results, baseline_key="naive_rag", test_name="naive_vs_agent")
    comparison["total_elapsed_time"] = total_elapsed

    # Save results
    output_path = save_results(
        comparison,
        project_root / "evaluation_results",
        prefix="naive_vs_agent_eval",
    )

    # Print summary
    print("\n" + "=" * 70)
    print("NAIVE RAG VS RAG AGENT EVALUATION SUMMARY")
    print("=" * 70)
    print_summary(comparison, baseline_key="naive_rag", configs_to_show=configs_to_run)

    # Print detailed metrics for documentation
    print("\n" + "=" * 70)
    print("METRICS FOR DOCUMENTATION")
    print("=" * 70)
    print("\nUse these values to fill in the TODO placeholders:\n")

    if "naive_rag" in results and results["naive_rag"]:
        naive_metrics = results["naive_rag"].get("metrics", {})
        print("Naive RAG (baseline):")
        print(f"  - Context precision: {naive_metrics.get('context_precision', 'N/A')}")
        print(f"  - Context recall: {naive_metrics.get('context_recall', 'N/A')}")
        print(f"  - Faithfulness: {naive_metrics.get('faithfulness', 'N/A')}")
        print(f"  - Answer relevancy: {naive_metrics.get('answer_relevancy', 'N/A')}")

    if "rag_agent" in results and results["rag_agent"]:
        agent_metrics = results["rag_agent"].get("metrics", {})
        print("\nRAG Agent (full):")
        print(f"  - Context precision: {agent_metrics.get('context_precision', 'N/A')}")
        print(f"  - Context recall: {agent_metrics.get('context_recall', 'N/A')}")
        print(f"  - Faithfulness: {agent_metrics.get('faithfulness', 'N/A')}")
        print(f"  - Answer relevancy: {agent_metrics.get('answer_relevancy', 'N/A')}")

    if "rag_agent_kg" in results and results["rag_agent_kg"]:
        kg_metrics = results["rag_agent_kg"].get("metrics", {})
        print("\nRAG Agent + KG:")
        print(f"  - Context precision: {kg_metrics.get('context_precision', 'N/A')}")
        print(f"  - Context recall: {kg_metrics.get('context_recall', 'N/A')}")
        print(f"  - Faithfulness: {kg_metrics.get('faithfulness', 'N/A')}")
        print(f"  - Answer relevancy: {kg_metrics.get('answer_relevancy', 'N/A')}")

    print(f"\nResults saved to: {output_path}")

    # Final verdict
    print_verdict(comparison.get("summary", {}), test_name="NAIVE VS RAG AGENT")

    if "error" in comparison:
        # Nothing could be compared (e.g. the baseline failed): do not report success
        sys.exit(1)


if __name__ == "__main__":
    main()
