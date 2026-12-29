"""Batch evaluator for running multiple experiment configurations.

This module provides functionality to evaluate the RAG agent across multiple
configurations, enabling systematic comparison and experimentation.
"""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from ...agent import RAGAgent, create_rag_agent
from ..datasets.base_loader import BaseDatasetLoader
from ..pipelines.evaluation_pipeline import EvaluationPipeline

logger = logging.getLogger(__name__)


class BatchEvaluator:
    """Evaluate agent across multiple configurations."""

    def __init__(
        self,
        base_config: dict[str, Any] | None = None,
        max_workers: int = 1,
        rate_limit_delay: float = 0.0,
    ):
        """Initialize batch evaluator.

        Args:
            base_config: Base configuration for agent creation.
            max_workers: Maximum number of parallel workers (1 = sequential).
            rate_limit_delay: Delay between evaluations in seconds (for API rate limiting).
        """
        self.base_config = base_config or {}
        self.max_workers = max_workers
        self.rate_limit_delay = rate_limit_delay

    def create_agent_from_config(
        self, config: dict[str, Any], documents: list | None = None
    ) -> RAGAgent:
        """Create agent from configuration.

        Args:
            config: Agent configuration dictionary.
            documents: Optional documents for agent initialization.

        Returns:
            Configured RAGAgent instance.
        """
        # Merge base config with specific config
        merged_config = {**self.base_config, **config}

        # Extract agent parameters
        agent_params = {
            "model_name": merged_config.get("model_name", "gpt-4o-mini"),
            "temperature": merged_config.get("temperature", 0),
            "chunk_size": merged_config.get("chunk_size", 200),
            "chunk_overlap": merged_config.get("chunk_overlap", 50),
        }

        # Create agent
        if documents:
            return create_rag_agent(documents=documents, **agent_params)
        else:
            # Use base documents from config if available
            base_docs = merged_config.get("documents", [])
            if base_docs:
                return create_rag_agent(documents=base_docs, **agent_params)
            else:
                raise ValueError("No documents provided for agent creation")

    def evaluate_configuration(
        self,
        config: dict[str, Any],
        dataset: BaseDatasetLoader,
        experiment_name: str,
        documents: list | None = None,
        max_examples: int | None = None,
        random_seed: int | None = None,
        randomize: bool = True,
        progress_callback: Callable | None = None,
    ) -> dict[str, Any]:
        """Evaluate a single configuration.

        Args:
            config: Configuration dictionary for this experiment.
            dataset: Dataset to evaluate on.
            experiment_name: Name for this experiment.
            documents: Optional documents for agent initialization.
            max_examples: Maximum examples to evaluate.
            random_seed: Optional random seed for reproducible example selection.
            randomize: Whether to randomize example order before selecting max_examples.
            progress_callback: Optional progress callback.

        Returns:
            Experiment results dictionary.
        """
        try:
            # Create agent
            agent = self.create_agent_from_config(config, documents)

            # Create pipeline with eval LLM if specified in config
            pipeline = EvaluationPipeline(
                agent=agent,
                enable_ragas=config.get("enable_ragas", True),
                enable_workflow=config.get("enable_workflow", True),
                enable_multi_hop=config.get("enable_multi_hop", False),
                eval_llm_provider=config.get("eval_llm_provider"),
                eval_llm_model=config.get("eval_llm_model"),
            )

            # Run evaluation
            result = pipeline.run_evaluation(
                dataset=dataset,
                experiment_name=experiment_name,
                max_examples=max_examples,
                random_seed=random_seed,
                randomize=randomize,
                config=config,
                progress_callback=progress_callback,
            )

            return result
        except Exception as e:
            logger.error(f"Error evaluating configuration {experiment_name}: {e}", exc_info=True)
            return {
                "experiment_name": experiment_name,
                "error": str(e),
                "config": config,
            }

    def evaluate_multiple_configurations(
        self,
        configurations: list[dict[str, Any]],
        dataset: BaseDatasetLoader,
        experiment_name_prefix: str = "batch",
        documents: list | None = None,
        max_examples: int | None = None,
        random_seed: int | None = None,
        randomize: bool = True,
        progress_callback: Callable | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate multiple configurations.

        Args:
            configurations: List of configuration dictionaries.
            dataset: Dataset to evaluate on.
            experiment_name_prefix: Prefix for experiment names.
            documents: Optional documents for agent initialization.
            max_examples: Maximum examples per configuration.
            random_seed: Optional random seed for reproducible example selection.
                Same seed used for all configurations for fair comparison.
            randomize: Whether to randomize example order before selecting max_examples.
            progress_callback: Optional progress callback.

        Returns:
            List of experiment result dictionaries.
        """
        results = []

        if self.max_workers == 1:
            # Sequential evaluation
            for i, config in enumerate(configurations):
                experiment_name = f"{experiment_name_prefix}_{i + 1}"
                if "name" in config:
                    experiment_name = f"{experiment_name_prefix}_{config['name']}"

                if progress_callback:
                    progress_callback(
                        i + 1,
                        len(configurations),
                        f"Evaluating configuration {i + 1}/{len(configurations)}: {experiment_name}",
                    )

                result = self.evaluate_configuration(
                    config=config,
                    dataset=dataset,
                    experiment_name=experiment_name,
                    documents=documents,
                    max_examples=max_examples,
                    random_seed=random_seed,
                    randomize=randomize,
                    progress_callback=progress_callback,
                )
                results.append(result)

                # Rate limiting
                if self.rate_limit_delay > 0 and i < len(configurations) - 1:
                    import time

                    time.sleep(self.rate_limit_delay)
        else:
            # Parallel evaluation
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {}
                for i, config in enumerate(configurations):
                    experiment_name = f"{experiment_name_prefix}_{i + 1}"
                    if "name" in config:
                        experiment_name = f"{experiment_name_prefix}_{config['name']}"

                    future = executor.submit(
                        self.evaluate_configuration,
                        config=config,
                        dataset=dataset,
                        experiment_name=experiment_name,
                        documents=documents,
                        max_examples=max_examples,
                        random_seed=random_seed,
                        randomize=randomize,
                        progress_callback=progress_callback,
                    )
                    futures[future] = (i, experiment_name)

                # Collect results as they complete
                for future in as_completed(futures):
                    i, experiment_name = futures[future]
                    try:
                        result = future.result()
                        results.append(result)
                        if progress_callback:
                            progress_callback(
                                len(results),
                                len(configurations),
                                f"Completed {experiment_name}",
                            )
                    except Exception as e:
                        logger.error(f"Error in parallel evaluation: {e}", exc_info=True)
                        results.append(
                            {
                                "experiment_name": experiment_name,
                                "error": str(e),
                            }
                        )

        return results

    def generate_comparison_report(
        self, results: list[dict[str, Any]], output_path: str | None = None
    ) -> dict[str, Any]:
        """Generate comparison report from multiple experiment results.

        Args:
            results: List of experiment result dictionaries.
            output_path: Optional path to save report.

        Returns:
            Comparison report dictionary.
        """
        # Filter out failed experiments
        successful_results = [r for r in results if "error" not in r]

        if not successful_results:
            return {"error": "No successful experiments to compare"}

        # Extract metrics for comparison
        comparison = {
            "total_experiments": len(results),
            "successful_experiments": len(successful_results),
            "failed_experiments": len(results) - len(successful_results),
            "experiments": [],
        }

        # Collect all metric names
        all_metrics = set()
        for result in successful_results:
            metrics = result.get("metrics", {})
            all_metrics.update(metrics.keys())

        # Build comparison table
        for result in successful_results:
            exp_data = {
                "experiment_name": result.get("experiment_name", "unknown"),
                "experiment_id": result.get("experiment_id", "unknown"),
                "config": result.get("config", {}),
                "metrics": result.get("metrics", {}),
                "num_queries": result.get("num_queries", 0),
            }
            comparison["experiments"].append(exp_data)

        # Calculate summary statistics
        comparison["metric_summary"] = {}
        for metric in all_metrics:
            values = [
                r.get("metrics", {}).get(metric)
                for r in successful_results
                if r.get("metrics", {}).get(metric) is not None
                and not (
                    isinstance(r.get("metrics", {}).get(metric), float)
                    and str(r.get("metrics", {}).get(metric)) == "nan"
                )
            ]
            if values:
                comparison["metric_summary"][metric] = {
                    "mean": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                    "count": len(values),
                }

        # Save report if path provided
        if output_path:
            import json
            from pathlib import Path

            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(comparison, f, indent=2)

        return comparison
