"""Shared experiment runner utilities for evaluation scripts.

This module consolidates common functionality used across evaluation scripts:
- run_single_config(): Run evaluation for a single agent configuration
- compare_results(): Compare metrics across configurations
- save_results(): Save evaluation results to JSON
- print_summary(): Print formatted evaluation summary
- SharedResourcePool: Pool shared resources across evaluation configurations
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from rag_agent.agent import RAGAgent, create_rag_agent
from rag_agent.evaluation.datasets.mirage_loader import MIRAGELoader
from rag_agent.evaluation.pipelines.evaluation_pipeline import EvaluationPipeline
from rag_agent.llm_providers import LLMProvider, get_embeddings_from_config, llm_request_count

logger = logging.getLogger(__name__)

# Default RAGAS metrics for comparison
DEFAULT_KEY_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

# Workflow metrics (informational)
DEFAULT_WORKFLOW_METRICS = [
    "retrieval_decision_accuracy_accuracy",
    "graph_step_efficiency_avg_steps",
    "retrieval_call_count_avg_calls",
]


class SharedResourcePool:
    """Pool shared resources across evaluation configurations.

    Reuses expensive resources (embeddings, vector store, BM25 index)
    when evaluating multiple configurations with the same documents.
    This significantly reduces setup time for multi-config evaluations.
    """

    def __init__(
        self,
        documents: list[Document],
        embeddings_provider: str | LLMProvider = LLMProvider.OPENAI,
        embeddings_model: str | None = None,
        chunk_size: int = 100,
        chunk_overlap: int = 50,
        vectorstore_type: str = "in_memory",
        vectorstore_path: str | None = None,
        table_name: str = "documents",
        reuse_existing: bool = False,
    ):
        """Initialize shared resource pool.

        Args:
            documents: List of LangChain documents to index.
            embeddings_provider: Embeddings provider to use.
            embeddings_model: Optional embeddings model name.
            chunk_size: Target size of each chunk in tokens.
            chunk_overlap: Number of overlapping tokens between chunks.
            vectorstore_type: Type of vector store to create.
            vectorstore_path: Path for persistent vector store.
            table_name: Table name for persistent vector store.
            reuse_existing: Whether to reuse existing vector store.
        """
        from rag_agent.document_loader import create_vector_store, split_documents

        self.documents = documents
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vectorstore_type = vectorstore_type
        self.vectorstore_path = vectorstore_path
        self.table_name = table_name
        self.reuse_existing = reuse_existing

        # Create embeddings (shared across all configs)
        logger.info(f"Creating shared embeddings: {embeddings_provider}")
        self.embeddings = get_embeddings_from_config(
            provider=embeddings_provider, model_name=embeddings_model
        )

        # Split documents (shared across all configs)
        logger.info(f"Splitting {len(documents)} documents (chunk_size={chunk_size})...")
        self.doc_splits = split_documents(documents, chunk_size, chunk_overlap)

        # Create vector store (shared across all configs)
        logger.info(f"Creating shared vector store: {vectorstore_type}")
        self.vectorstore = create_vector_store(
            self.doc_splits,
            self.embeddings,
            vectorstore_type=vectorstore_type,
            vectorstore_path=vectorstore_path,
            table_name=table_name,
            mode="overwrite" if not reuse_existing else "append",
            reuse_existing=reuse_existing,
        )

        # BM25 index will be created lazily when needed
        self._bm25_index = None

    def get_retriever(
        self,
        config: dict[str, Any],
        provider: str,
        model_name: str,
        temperature: float = 0,
    ) -> RAGAgent:
        """Create RAGAgent using shared resources.

        Args:
            config: Agent configuration dictionary.
            provider: LLM provider (e.g., "openai", "ollama").
            model_name: Model name (e.g., "gpt-4o-mini").
            temperature: Temperature for model responses.

        Returns:
            Configured RAGAgent instance using shared resources.
        """
        # Create dense retriever from shared vectorstore
        retriever_k = config.get("retriever_top_k") or config.get("hybrid_top_k", 20)
        dense_retriever = self.vectorstore.as_retriever(search_kwargs={"k": retriever_k})

        # Check if hybrid retrieval is enabled
        enable_hybrid = config.get("enable_hybrid_retrieval", True)

        if enable_hybrid and (self.doc_splits or not self.reuse_existing):
            from rag_agent.retrieval.hybrid_retriever import create_hybrid_retriever

            # Create reranker if enabled
            reranker = None
            if config.get("enable_reranking", True):
                from rag_agent.retrieval.reranker import CrossEncoderReranker

                rerank_model = config.get("rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
                reranker = CrossEncoderReranker(model_name=rerank_model)

            # Create knowledge graph retriever if enabled
            kg_retriever = None
            if config.get("enable_knowledge_graph", False):
                from rag_agent.retrieval.domain_agnostic_kg import (
                    EnhancedKnowledgeGraphBuilder,
                    EnhancedKnowledgeGraphRetriever,
                )

                kg_builder = EnhancedKnowledgeGraphBuilder(
                    spacy_model="en_core_web_lg",
                    min_entity_confidence=0.4,
                    min_relation_confidence=0.5,
                )
                kg_graph, entity_to_chunks = kg_builder.build_graph(self.doc_splits)
                if kg_graph and kg_graph.number_of_nodes() > 0:
                    kg_retriever = EnhancedKnowledgeGraphRetriever(
                        knowledge_graph=kg_graph,
                        documents=self.doc_splits,
                        entity_to_chunks=entity_to_chunks,
                        max_hops=2,
                        confidence_decay=0.7,
                        use_semantic_matching=True,
                    )
                    logger.info(
                        "Knowledge graph built: %d entities, %d relations",
                        kg_graph.number_of_nodes(),
                        kg_graph.number_of_edges(),
                    )

            # Create hybrid retriever
            retriever = create_hybrid_retriever(
                dense_retriever=dense_retriever,
                documents=self.doc_splits,
                weights=config.get("hybrid_weights"),
                top_k=retriever_k,
                reranker=reranker,
                rerank_top_k=config.get("rerank_top_k"),
                kg_retriever=kg_retriever,
            )
        else:
            retriever = dense_retriever

        # Create agent with shared retriever
        agent = RAGAgent(
            retriever=retriever,
            model_name=model_name,
            model_provider=provider,
            temperature=temperature,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            enable_hyde=config.get("enable_hyde", True),
            enable_query_decomposition=config.get("enable_query_decomposition", True),
            max_retrieval_attempts=config.get("max_retrieval_attempts", 2),
            enable_mmr=config.get("enable_mmr", False),
            mmr_lambda=config.get("mmr_lambda", 0.5),
            embeddings=self.embeddings if config.get("enable_mmr", False) else None,
        )

        return agent


def run_single_config(
    config_name: str,
    config: dict[str, Any],
    pool_docs: list[Document],
    dataset: MIRAGELoader,
    provider: str,
    model_name: str,
    num_examples: int,
    experiment_prefix: str = "experiment",
    verbose: bool = True,
    max_workers: int = 4,
    use_async: bool = False,
) -> dict[str, Any]:
    """Run evaluation for a single agent configuration.

    Args:
        config_name: Name of this configuration (e.g., "baseline", "with_kg").
        config: Configuration dict with agent parameters. Keys may include:
            - description: Human-readable description
            - enable_hyde, enable_hybrid_retrieval, enable_reranking, etc.
            - chunk_size, chunk_overlap, retriever_top_k
            - mmr_lambda (if enable_mmr is True)
        pool_docs: List of LangChain Documents for the retrieval pool.
        dataset: MIRAGELoader instance with examples.
        provider: LLM provider (e.g., "openai", "ollama").
        model_name: Model name (e.g., "gpt-4o-mini").
        num_examples: Number of examples to evaluate.
        experiment_prefix: Prefix for experiment name (default: "experiment").
        verbose: Whether to print progress and results (default: True).

    Returns:
        Dict with:
            - metrics: Dict of metric name -> value
            - experiment_id: Unique experiment ID
            - elapsed_time: Time in seconds
        Or on error:
            - error: Error message
            - config_name: Configuration name
    """
    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Running: {config_name}")
        print(f"  Description: {config.get('description', 'N/A')}")
        for key in [
            "enable_hyde",
            "enable_hybrid_retrieval",
            "enable_reranking",
            "enable_query_decomposition",
            "enable_knowledge_graph",
            "enable_mmr",
        ]:
            if key in config:
                print(f"  {key}: {config[key]}")
        if config.get("enable_mmr"):
            print(f"  mmr_lambda: {config.get('mmr_lambda', 0.5)}")
        print(f"{'=' * 60}")

    start_time = time.time()
    requests_before = llm_request_count()

    try:
        agent = create_rag_agent(
            documents=pool_docs,
            model_provider=provider,
            model_name=model_name,
            temperature=0,
            embeddings_provider=config.get(
                "embeddings_provider", os.getenv("EVAL_EMBEDDINGS_PROVIDER")
            ),
            embeddings_model=config.get("embeddings_model", os.getenv("EVAL_EMBEDDINGS_MODEL")),
            chunk_size=config.get("chunk_size", 100),
            chunk_overlap=config.get("chunk_overlap", 50),
            enable_hyde=config.get("enable_hyde", True),
            enable_hybrid_retrieval=config.get("enable_hybrid_retrieval", True),
            hybrid_weights=config.get("hybrid_weights"),
            enable_reranking=config.get("enable_reranking", True),
            enable_query_decomposition=config.get("enable_query_decomposition", True),
            enable_knowledge_graph=config.get("enable_knowledge_graph", False),
            enable_mmr=config.get("enable_mmr", False),
            mmr_lambda=config.get("mmr_lambda", 0.5),
            retriever_top_k=config.get("retriever_top_k", None),
            max_retrieval_attempts=config.get("max_retrieval_attempts", 2),
        )
        if verbose:
            print("  Agent created")

        pipeline = EvaluationPipeline(
            agent=agent,
            enable_ragas=True,
            enable_workflow=True,
            enable_multi_hop=True,
            context_fallback=config.get(
                "context_fallback", os.getenv("EVAL_CONTEXT_FALLBACK", "use")
            ),
            # A judge distinct from the generating model avoids self-grading bias
            eval_llm_provider=config.get("eval_llm_provider", os.getenv("EVAL_LLM_PROVIDER")),
            eval_llm_model=config.get("eval_llm_model", os.getenv("EVAL_LLM_MODEL")),
        )

        experiment_config = {
            "test": f"{experiment_prefix}_evaluation",
            "config_name": config_name,
            "llm_provider": str(getattr(provider, "value", provider)),
            "llm_model": model_name,
            "embeddings_provider": config.get(
                "embeddings_provider", os.getenv("EVAL_EMBEDDINGS_PROVIDER")
            ),
            "embeddings_model": config.get("embeddings_model", os.getenv("EVAL_EMBEDDINGS_MODEL")),
            **{k: v for k, v in config.items() if k != "description"},
        }

        if use_async:
            import asyncio

            result = asyncio.run(
                pipeline.async_run_evaluation(
                    dataset=dataset,
                    experiment_name=f"{experiment_prefix}_{config_name}",
                    max_examples=num_examples,
                    randomize=False,  # Use first N examples to match targeted pool
                    config=experiment_config,
                    max_concurrent_queries=max_workers,
                )
            )
        else:
            result = pipeline.run_evaluation(
                dataset=dataset,
                experiment_name=f"{experiment_prefix}_{config_name}",
                max_examples=num_examples,
                randomize=False,  # Use first N examples to match targeted pool
                config=experiment_config,
                max_concurrent_queries=max_workers,
            )

        elapsed_time = time.time() - start_time

        if verbose:
            print(f"\n{config_name} Results (completed in {elapsed_time:.1f}s):")
            print(f"  Experiment ID: {result.get('experiment_id', 'N/A')}")
            metrics = result.get("metrics", {})
            for metric, value in sorted(metrics.items()):
                if value is not None:
                    if isinstance(value, float):
                        print(f"  {metric}: {value:.4f}")
                    else:
                        print(f"  {metric}: {value}")

        return {
            "metrics": result.get("metrics", {}),
            "experiment_id": result.get("experiment_id"),
            "elapsed_time": elapsed_time,
            "query_summary": result.get("query_summary"),
            "metric_coverage": result.get("metric_coverage"),
            "judge": (result.get("config") or {}).get("judge"),
            "context_fallback": (result.get("config") or {}).get("context_fallback"),
            "llm_requests": llm_request_count() - requests_before,
        }
    except Exception as e:
        logger.exception("Error running %s: %s", config_name, e)
        if verbose:
            print(f"ERROR running {config_name}: {e}")
            import traceback

            traceback.print_exc()
        return {"error": str(e), "config_name": config_name}


def _judge_label(judge: dict[str, Any] | None) -> str:
    """Short human-readable description of the RAGAS judge used for a run."""
    if not judge:
        return "unknown"
    return f"{judge.get('llm') or 'ragas default'} ({judge.get('llm_source')})"


def _run_warnings(name: str, run: dict[str, Any], key_metrics: list[str]) -> list[str]:
    """Warnings about how trustworthy one run's own metrics are."""
    warnings: list[str] = []
    judge = run.get("judge") or {}
    if judge.get("fallback"):
        warnings.append(
            f"{name}: the configured eval LLM could not be created; graded by {_judge_label(judge)}"
        )
    summary = run.get("query_summary") or {}
    excluded = summary.get("failed", 0) + summary.get("skipped", 0)
    if excluded:
        warnings.append(
            f"{name}: {excluded} of {summary.get('total')} queries failed or were skipped and "
            "are excluded from its metrics"
        )
    fallback = summary.get("gold_context_fallback", 0)
    if fallback:
        warnings.append(
            f"{name}: {fallback} of {summary.get('scored')} scored queries retrieved nothing and "
            "were graded against the dataset's gold contexts (context metrics are optimistic)"
        )
    no_retrieval = summary.get("no_retrieval_excluded", 0)
    if no_retrieval:
        warnings.append(
            f"{name}: {no_retrieval} of {summary.get('total')} queries answered without retrieval "
            "and are excluded from its RAGAS metrics"
        )
    for metric in key_metrics:
        counts = (run.get("metric_coverage") or {}).get(metric)
        if counts and counts["scored"] < counts["total"]:
            warnings.append(
                f"{name}: {metric} is based on {counts['scored']} of {counts['total']} examples"
            )
    return warnings


def comparability_warnings(
    baseline_key: str,
    baseline: dict[str, Any],
    config_name: str,
    config: dict[str, Any],
    key_metrics: list[str],
) -> list[str]:
    """Explain why metric differences between two runs may not be a like-for-like comparison.

    Args:
        baseline_key: Name of the baseline configuration.
        baseline: Baseline result from ``run_single_config``.
        config_name: Name of the configuration being compared.
        config: Its result from ``run_single_config``.
        key_metrics: Metrics whose coverage matters.

    Returns:
        Human-readable warnings; empty when nothing suspicious was recorded.
    """
    warnings = _run_warnings(config_name, config, key_metrics)

    base_judge, cfg_judge = baseline.get("judge"), config.get("judge")
    if base_judge and cfg_judge:
        base_id = (base_judge.get("llm"), base_judge.get("llm_source"))
        cfg_id = (cfg_judge.get("llm"), cfg_judge.get("llm_source"))
        if base_id != cfg_id:
            warnings.append(
                f"{config_name}: graded by a different judge than {baseline_key} "
                f"({_judge_label(cfg_judge)} vs {_judge_label(base_judge)}); "
                "metric differences are not like-for-like"
            )

    base_mode, cfg_mode = baseline.get("context_fallback"), config.get("context_fallback")
    if base_mode and cfg_mode and base_mode != cfg_mode:
        warnings.append(
            f"{config_name}: context_fallback='{cfg_mode}' but {baseline_key} used "
            f"'{base_mode}'; context-based metrics are computed on different query sets"
        )

    base_scored = (baseline.get("query_summary") or {}).get("scored")
    cfg_scored = (config.get("query_summary") or {}).get("scored")
    if base_scored is not None and cfg_scored is not None and base_scored != cfg_scored:
        warnings.append(
            f"{config_name}: metrics are based on {cfg_scored} scored queries vs {base_scored} "
            f"for {baseline_key}"
        )
    return warnings


def compare_results(
    results_dict: dict[str, dict[str, Any]],
    baseline_key: str = "baseline",
    test_name: str = "evaluation",
    key_metrics: list[str] | None = None,
    workflow_metrics: list[str] | None = None,
    improvement_threshold: float = 0.05,
    regression_threshold: float = -0.05,
) -> dict[str, Any]:
    """Compare evaluation results across configurations.

    Args:
        results_dict: Dict of config_name -> results from run_single_config().
        baseline_key: Key for the baseline configuration (default: "baseline").
        test_name: Name of the test for metadata (default: "evaluation").
        key_metrics: Metrics to use for improvement/regression detection.
            Defaults to DEFAULT_KEY_METRICS.
        workflow_metrics: Additional metrics to include (informational only).
            Defaults to DEFAULT_WORKFLOW_METRICS.
        improvement_threshold: Diff threshold for marking improvement (default: 0.05).
        regression_threshold: Diff threshold for marking regression (default: -0.05).

    Returns:
        Dict with:
            - timestamp: ISO timestamp
            - test: Test name
            - configurations: Dict of config_name -> {metrics, experiment_id, elapsed_time}
            - comparison: Dict of metric comparisons
            - summary: Dict with improvements, regressions, stable lists
        Or on baseline error:
            - error: Error message
    """
    if key_metrics is None:
        key_metrics = DEFAULT_KEY_METRICS
    if workflow_metrics is None:
        workflow_metrics = DEFAULT_WORKFLOW_METRICS

    baseline = results_dict.get(baseline_key, {})
    if "error" in baseline:
        return {"error": f"Baseline ({baseline_key}) evaluation failed"}

    baseline_metrics = baseline.get("metrics", {})
    if not baseline_metrics:
        summary = baseline.get("query_summary") or {}
        detail = (
            f" ({summary.get('failed', 0) + summary.get('skipped', 0)} of {summary.get('total')} "
            "queries failed or were skipped)"
            if summary.get("total")
            else ""
        )
        return {"error": f"Baseline ({baseline_key}) produced no metrics{detail}"}
    comparison = {
        "timestamp": datetime.now().isoformat(),
        "test": test_name,
        "configurations": {
            baseline_key: {
                "metrics": baseline_metrics,
                "experiment_id": baseline.get("experiment_id"),
                "elapsed_time": baseline.get("elapsed_time"),
                "query_summary": baseline.get("query_summary"),
                "metric_coverage": baseline.get("metric_coverage"),
                "judge": baseline.get("judge"),
            }
        },
        "comparison": {},
        "summary": {
            "improvements": [],
            "regressions": [],
            "stable": [],
            "warnings": _run_warnings(baseline_key, baseline, key_metrics),
        },
    }

    for config_name, results in results_dict.items():
        if config_name == baseline_key or "error" in results:
            continue

        config_metrics = results.get("metrics", {})
        if not config_metrics:
            comparison["summary"]["warnings"].append(
                f"{config_name}: produced no metrics and could not be compared"
            )
        comparison["configurations"][config_name] = {
            "metrics": config_metrics,
            "experiment_id": results.get("experiment_id"),
            "elapsed_time": results.get("elapsed_time"),
            "query_summary": results.get("query_summary"),
            "metric_coverage": results.get("metric_coverage"),
            "judge": results.get("judge"),
        }
        comparison["summary"]["warnings"].extend(
            comparability_warnings(baseline_key, baseline, config_name, results, key_metrics)
        )

        # Compare key metrics (used for improvement/regression detection)
        for metric in key_metrics:
            baseline_val = baseline_metrics.get(metric)
            config_val = config_metrics.get(metric)
            if baseline_val is not None and config_val is not None:
                if isinstance(baseline_val, int | float) and isinstance(config_val, int | float):
                    diff = config_val - baseline_val
                    pct_change = (
                        (diff / baseline_val * 100)
                        if baseline_val != 0
                        else (100 if config_val > 0 else 0)
                    )
                    key = f"{config_name}_{metric}"
                    comparison["comparison"][key] = {
                        "baseline": baseline_val,
                        config_name: config_val,
                        "diff": diff,
                        "pct_change": pct_change,
                        "regression": diff < regression_threshold,
                        "improvement": diff > improvement_threshold,
                    }

                    if diff < regression_threshold:
                        comparison["summary"]["regressions"].append(key)
                    elif diff > improvement_threshold:
                        comparison["summary"]["improvements"].append(key)
                    else:
                        comparison["summary"]["stable"].append(key)

        # Compare workflow metrics (informational, no regression detection)
        for metric in workflow_metrics:
            baseline_val = baseline_metrics.get(metric)
            config_val = config_metrics.get(metric)
            if baseline_val is not None and config_val is not None:
                key = f"{config_name}_{metric}"
                comparison["comparison"][key] = {
                    "baseline": baseline_val,
                    config_name: config_val,
                    "diff": (
                        config_val - baseline_val if isinstance(config_val, int | float) else None
                    ),
                }

    return comparison


def save_results(
    comparison: dict[str, Any],
    output_dir: Path | str,
    prefix: str = "eval",
) -> Path:
    """Save evaluation comparison results to JSON.

    Args:
        comparison: Comparison dict from compare_results().
        output_dir: Directory to save results to.
        prefix: Filename prefix (default: "eval").

    Returns:
        Path to the saved JSON file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{prefix}_{timestamp}.json"

    with open(output_path, "w") as f:
        json.dump(comparison, f, indent=2, default=str)

    return output_path


def print_summary(
    comparison: dict[str, Any],
    baseline_key: str = "baseline",
    configs_to_show: list[str] | None = None,
    show_workflow: bool = False,
) -> None:
    """Print formatted evaluation summary.

    Args:
        comparison: Comparison dict from compare_results().
        baseline_key: Key for the baseline configuration.
        configs_to_show: List of config names to show. If None, shows all.
        show_workflow: Whether to show workflow metrics (default: False).
    """
    if "error" in comparison:
        print(f"ERROR: {comparison['error']}")
        return

    warnings = comparison.get("summary", {}).get("warnings", [])
    if warnings:
        print("\nCOMPARABILITY WARNINGS (differences below may not be like-for-like):")
        for warning in warnings:
            print(f"  ! {warning}")

    # Print total time if available
    if "total_elapsed_time" in comparison:
        elapsed = comparison["total_elapsed_time"]
        print(f"\nTotal evaluation time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")

    # Print baseline metrics
    configs = comparison.get("configurations", {})
    if baseline_key in configs:
        baseline_metrics = configs[baseline_key].get("metrics", {})
        print("\n" + "-" * 40)
        print(f"{baseline_key.upper()}:")
        for metric in DEFAULT_KEY_METRICS:
            val = baseline_metrics.get(metric)
            if val is not None:
                print(f"  {metric}: {val:.4f}")

    # Determine which configs to show
    if configs_to_show is None:
        configs_to_show = [k for k in configs.keys() if k != baseline_key]

    # Print comparison for each config
    for config_name in configs_to_show:
        if config_name == baseline_key or config_name not in configs:
            continue
        print("\n" + "-" * 40)
        print(f"{config_name.upper()} vs {baseline_key.upper()}:")
        for key, data in comparison.get("comparison", {}).items():
            if not key.startswith(config_name):
                continue
            metric = key.replace(f"{config_name}_", "")

            # Skip workflow metrics unless requested
            if not show_workflow and metric in DEFAULT_WORKFLOW_METRICS:
                continue

            if isinstance(data, dict) and "diff" in data and data["diff"] is not None:
                diff = data["diff"]
                pct = data.get("pct_change", 0)
                status = ""
                if data.get("regression"):
                    status = " [REGRESSION]"
                elif data.get("improvement"):
                    status = " [IMPROVEMENT]"

                baseline_val = data.get("baseline")
                new_val = data.get(config_name)
                if isinstance(baseline_val, float) and isinstance(new_val, float):
                    print(
                        f"  {metric}: {baseline_val:.4f} -> {new_val:.4f} "
                        f"({diff:+.4f}, {pct:+.1f}%){status}"
                    )

    # Print summary
    print("\n" + "-" * 40)
    print("SUMMARY:")
    summary = comparison.get("summary", {})
    if summary.get("improvements"):
        print(f"  IMPROVEMENTS: {', '.join(summary['improvements'])}")
    else:
        print("  IMPROVEMENTS: None")
    if summary.get("regressions"):
        print(f"  REGRESSIONS: {', '.join(summary['regressions'])}")
    else:
        print("  REGRESSIONS: None")
    if summary.get("stable"):
        print(f"  STABLE: {', '.join(summary['stable'])}")


def print_verdict(summary: dict[str, list[str]], test_name: str = "EVALUATION") -> None:
    """Print final verdict based on summary.

    Args:
        summary: Summary dict with improvements, regressions, stable lists.
        test_name: Name to include in verdict message.
    """
    print("\n" + "=" * 70)
    compared = any(summary.get(key) for key in ("regressions", "improvements", "stable"))
    if summary.get("regressions"):
        print(f"{test_name}: REGRESSIONS DETECTED - Review configuration")
    elif not compared:
        print(f"{test_name}: INCONCLUSIVE - no metrics were compared (see errors above)")
    elif summary.get("improvements"):
        print(f"{test_name}: PASSED - Some configurations show improvements")
    else:
        print(f"{test_name}: PASSED - Configurations maintain performance")
    if compared and summary.get("warnings"):
        print("NOTE: comparability warnings apply; the verdict may not be like-for-like.")
    print("=" * 70)


def load_mirage_pool(
    num_examples: int,
    noise_docs: int = 500,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[MIRAGELoader, list[Document]]:
    """Load MIRAGE dataset and build targeted retrieval pool.

    Args:
        num_examples: Number of examples to use.
        noise_docs: Number of noise documents to add (default: 500).
        seed: Random seed for reproducibility (default: 42).
        verbose: Whether to print progress (default: True).

    Returns:
        Tuple of (MIRAGELoader, pool_docs).
    """
    if verbose:
        print("\nLoading MIRAGE dataset...")
    dataset = MIRAGELoader()
    examples = dataset.get_examples()
    if verbose:
        print(f"Dataset loaded: {len(examples)} total examples")

    # Get targeted retrieval pool (GT docs + noise)
    if verbose:
        print("Building targeted retrieval pool...")
    test_examples = examples[:num_examples]
    targeted_pool = dataset.get_targeted_retrieval_pool(
        examples=test_examples,
        noise_docs=noise_docs,
        seed=seed,
    )
    gt_doc_count = sum(len(ex.contexts) for ex in test_examples)
    pool_docs = [Document(page_content=doc) for doc in targeted_pool if doc]
    if verbose:
        print(
            f"Targeted pool: {len(pool_docs)} docs "
            f"({gt_doc_count} GT + {len(pool_docs) - gt_doc_count} noise)"
        )

    return dataset, pool_docs
