#!/usr/bin/env python3
"""Generic experiment runner for RAG evaluation.

Supports running experiments with different configurations:
- Chunk size variations
- Top-K variations
- Noise pool variations
- Hybrid weight variations

Usage:
    python scripts/run_experiment.py --experiment chunk_size --values 250,500,750
    python scripts/run_experiment.py --experiment top_k --values 10,20,40,60
    python scripts/run_experiment.py --experiment noise_docs --values 100,300,500
    python scripts/run_experiment.py --experiment hybrid_weights --config bm25_heavy
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

from rag_agent.evaluation import MIRAGELoader, run_single_config  # noqa: E402

# Load environment
env_test_path = project_root / ".env.test"
if env_test_path.exists():
    load_dotenv(env_test_path, override=True)
else:
    load_dotenv()


# Predefined hybrid weight configurations
HYBRID_WEIGHT_CONFIGS = {
    "balanced": [0.4, 0.4, 0.2],
    "bm25_heavy": [0.6, 0.3, 0.1],
    "dense_heavy": [0.3, 0.6, 0.1],
    "kg_heavy": [0.3, 0.3, 0.4],
    "bm25_dense": [0.5, 0.5, 0.0],
}


def load_dataset_pool(num_examples: int, noise_docs: int) -> tuple[MIRAGELoader, list[Document]]:
    """Load MIRAGE dataset and build document pool."""
    dataset = MIRAGELoader()
    examples = dataset.get_examples()[:num_examples]
    targeted_pool = dataset.get_targeted_retrieval_pool(
        examples=examples, noise_docs=noise_docs, seed=42
    )
    pool_docs = [Document(page_content=doc) for doc in targeted_pool if doc]
    return dataset, pool_docs


def run_chunk_size_experiment(values: list, num_examples: int, noise_docs: int) -> list:
    """Run chunk size experiment."""
    print("\n" + "=" * 70)
    print("CHUNK SIZE EXPERIMENT")
    print("=" * 70)

    provider = os.getenv("LLM_PROVIDER", "openai")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    dataset, pool_docs = load_dataset_pool(num_examples, noise_docs)

    results = []
    for chunk_size in values:
        overlap = chunk_size // 5  # 20% overlap
        config = {
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
        }
        result = run_single_config(
            f"chunk_{chunk_size}",
            config,
            pool_docs,
            dataset,
            provider,
            model_name,
            num_examples,
            experiment_prefix="experiment",
        )
        results.append(result)

    return results


def run_top_k_experiment(values: list, num_examples: int, noise_docs: int) -> list:
    """Run top_k experiment."""
    print("\n" + "=" * 70)
    print("TOP-K EXPERIMENT")
    print("=" * 70)

    provider = os.getenv("LLM_PROVIDER", "openai")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    dataset, pool_docs = load_dataset_pool(num_examples, noise_docs)

    results = []
    for top_k in values:
        config = {
            "retriever_top_k": top_k,
        }
        result = run_single_config(
            f"topk_{top_k}",
            config,
            pool_docs,
            dataset,
            provider,
            model_name,
            num_examples,
            experiment_prefix="experiment",
        )
        results.append(result)

    return results


def run_noise_docs_experiment(values: list, num_examples: int) -> list:
    """Run noise_docs experiment."""
    print("\n" + "=" * 70)
    print("NOISE DOCS EXPERIMENT")
    print("=" * 70)

    provider = os.getenv("LLM_PROVIDER", "openai")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    dataset = MIRAGELoader()
    examples = dataset.get_examples()[:num_examples]

    results = []
    for noise_docs in values:
        targeted_pool = dataset.get_targeted_retrieval_pool(
            examples=examples, noise_docs=noise_docs, seed=42
        )
        pool_docs = [Document(page_content=doc) for doc in targeted_pool if doc]
        gt_count = sum(len(ex.contexts) for ex in examples)
        print(f"\nPool: {len(pool_docs)} docs ({gt_count} GT + {len(pool_docs) - gt_count} noise)")

        config = {
            "noise_docs": noise_docs,
            "pool_size": len(pool_docs),
            "gt_ratio": gt_count / len(pool_docs) if pool_docs else 0,
        }
        result = run_single_config(
            f"noise_{noise_docs}",
            config,
            pool_docs,
            dataset,
            provider,
            model_name,
            num_examples,
            experiment_prefix="experiment",
        )
        results.append(result)

    return results


def run_hybrid_weights_experiment(config_name: str, num_examples: int, noise_docs: int) -> list:
    """Run hybrid weights experiment."""
    print("\n" + "=" * 70)
    print(f"HYBRID WEIGHTS EXPERIMENT: {config_name}")
    print("=" * 70)

    if config_name not in HYBRID_WEIGHT_CONFIGS:
        print(f"Unknown config: {config_name}")
        print(f"Available: {list(HYBRID_WEIGHT_CONFIGS.keys())}")
        return []

    provider = os.getenv("LLM_PROVIDER", "openai")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    dataset, pool_docs = load_dataset_pool(num_examples, noise_docs)

    weights = HYBRID_WEIGHT_CONFIGS[config_name]
    config = {
        "hybrid_weights": weights,
        "enable_knowledge_graph": weights[2] > 0,
    }

    result = run_single_config(
        f"weights_{config_name}",
        config,
        pool_docs,
        dataset,
        provider,
        model_name,
        num_examples,
        experiment_prefix="experiment",
    )
    return [result]


def save_results(experiment_type: str, results: list) -> Path:
    """Save experiment results to JSON."""
    results_dir = project_root / "evaluation_results"
    results_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = results_dir / f"{experiment_type}_{timestamp}.json"

    output = {
        "experiment_type": experiment_type,
        "timestamp": datetime.now().isoformat(),
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\nResults saved to: {output_path}")
    return output_path


def print_comparison(results: list) -> None:
    """Print comparison table."""
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)

    # Extract key metrics
    metrics_to_show = ["context_recall", "context_precision", "faithfulness", "answer_relevancy"]

    # Header
    header = f"{'Experiment':<20}"
    for m in metrics_to_show:
        header += f"{m[:15]:<16}"
    print(header)
    print("-" * len(header))

    # Rows
    for result in results:
        if "error" in result:
            print(f"{result.get('config_name', 'unknown'):<20} ERROR: {result['error'][:50]}")
            continue

        experiment_name = result.get("experiment_id", "unknown")
        if experiment_name.startswith("experiment_"):
            experiment_name = experiment_name[11:]  # Strip prefix

        row = f"{experiment_name:<20}"
        metrics = result.get("metrics", {})
        for m in metrics_to_show:
            val = metrics.get(m)
            if val is not None and isinstance(val, float):
                row += f"{val:<16.4f}"
            else:
                row += f"{'N/A':<16}"
        print(row)


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation experiments")
    parser.add_argument(
        "--experiment",
        choices=["chunk_size", "top_k", "noise_docs", "hybrid_weights"],
        required=True,
        help="Type of experiment to run",
    )
    parser.add_argument(
        "--values",
        type=str,
        help="Comma-separated values to test (e.g., 250,500,750)",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Config name for hybrid_weights (balanced, bm25_heavy, dense_heavy, kg_heavy)",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=int(os.getenv("EVAL_EXAMPLES", "5")),
        help="Number of examples to evaluate (default: 5)",
    )
    parser.add_argument(
        "--noise-docs",
        type=int,
        default=int(os.getenv("EVAL_NOISE_DOCS", "500")),
        help="Number of noise documents (default: 500)",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("RAG EXPERIMENT RUNNER")
    print("=" * 70)
    print(f"Experiment: {args.experiment}")
    print(f"Examples: {args.examples}")
    print(f"Noise docs: {args.noise_docs}")

    results = []

    if args.experiment == "chunk_size":
        values = [int(v) for v in args.values.split(",")] if args.values else [250, 500, 750]
        results = run_chunk_size_experiment(values, args.examples, args.noise_docs)

    elif args.experiment == "top_k":
        values = [int(v) for v in args.values.split(",")] if args.values else [10, 20, 40]
        results = run_top_k_experiment(values, args.examples, args.noise_docs)

    elif args.experiment == "noise_docs":
        values = [int(v) for v in args.values.split(",")] if args.values else [100, 300, 500]
        results = run_noise_docs_experiment(values, args.examples)

    elif args.experiment == "hybrid_weights":
        if not args.config:
            print("Error: --config required for hybrid_weights experiment")
            print(f"Available configs: {list(HYBRID_WEIGHT_CONFIGS.keys())}")
            sys.exit(1)
        results = run_hybrid_weights_experiment(args.config, args.examples, args.noise_docs)

    # Print comparison and save results
    if results:
        print_comparison(results)
        save_results(args.experiment, results)


if __name__ == "__main__":
    main()
