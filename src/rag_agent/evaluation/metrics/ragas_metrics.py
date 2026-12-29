"""RAGAS metrics integration for RAG evaluation.

RAGAS (Retrieval Augmented Generation Assessment) provides comprehensive
metrics for evaluating RAG systems including faithfulness, answer relevancy,
context precision, context recall, and context utilization.
"""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Required RAGAS imports - fail immediately with clear error if missing
try:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )
except ImportError as e:
    raise ImportError(
        "RAGAS and required dependencies are not installed. "
        "Install them with: pip install 'rag-agent[evaluation]' or "
        "pip install ragas datasets\n"
        f"Original error: {e}"
    ) from e

# Optional RAGAS imports - these may not be available in all versions
try:
    from ragas.embeddings import LangchainEmbeddingsWrapper

    LANGCHAIN_EMBEDDINGS_WRAPPER_AVAILABLE = True
except ImportError:
    LANGCHAIN_EMBEDDINGS_WRAPPER_AVAILABLE = False
    LangchainEmbeddingsWrapper = None

try:
    from ragas.embeddings import OpenAIEmbeddings as RAGASOpenAIEmbeddings

    RAGAS_EMBEDDINGS_AVAILABLE = True
except ImportError:
    RAGAS_EMBEDDINGS_AVAILABLE = False
    RAGASOpenAIEmbeddings = None

# context_utilization may not be available in all RAGAS versions
try:
    from ragas.metrics import context_utilization
except ImportError:
    context_utilization = None


class TemperatureOverrideLLM:
    """Wrapper to override temperature settings for models that don't support custom temperature.

    Some models like gpt-5-nano only support default temperature (1.0).
    RAGAS internally sets temperature=0.01, which causes errors for these models.
    This wrapper intercepts and removes temperature from method calls.
    Also handles RAGAS-specific methods like set_run_config.
    """

    def __init__(self, llm: Any, model_name: str | None = None):
        self._llm = llm
        self._model_name = (
            model_name or getattr(llm, "model_name", None) or getattr(llm, "model", None)
        )

    def set_run_config(self, run_config: Any) -> None:
        """Handle RAGAS's set_run_config call.

        RAGAS calls this to configure the LLM, but ChatOpenAI doesn't have this method.
        We implement it as a no-op since we don't need to configure anything.
        """
        # No-op: gpt-5-nano doesn't need special configuration
        pass

    def __getattr__(self, name):
        # Handle set_run_config explicitly (RAGAS calls this)
        if name == "set_run_config":
            return self.set_run_config

        # Delegate all other attributes to wrapped LLM
        try:
            attr = getattr(self._llm, name)
            # If it's a callable method, wrap it to remove temperature
            if callable(attr) and self._model_name == "gpt-5-nano":

                def wrapper(*args, **kwargs):
                    # Remove temperature from kwargs
                    kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
                    return attr(*args, **kwargs)

                return wrapper
            return attr
        except AttributeError:
            # If the wrapped LLM doesn't have the attribute, raise AttributeError
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def invoke(self, *args, **kwargs):
        # Remove temperature from kwargs if model doesn't support it
        if self._model_name == "gpt-5-nano" and "temperature" in kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
        return self._llm.invoke(*args, **kwargs)

    def bind_tools(self, *args, **kwargs):
        # Remove temperature from kwargs if model doesn't support it
        if self._model_name == "gpt-5-nano" and "temperature" in kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
        return self._llm.bind_tools(*args, **kwargs)

    def with_structured_output(self, *args, **kwargs):
        # Remove temperature from kwargs if model doesn't support it
        if self._model_name == "gpt-5-nano" and "temperature" in kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
        return self._llm.with_structured_output(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        # Support direct call
        if self._model_name == "gpt-5-nano" and "temperature" in kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
        return self._llm(*args, **kwargs)


def _warn_incomplete_coverage(coverage: dict[str, dict[str, int]]) -> None:
    """Warn for every metric whose score is based on fewer examples than were evaluated.

    RAGAS yields NaN for an example whose judge call failed, and failed batches are dropped, so a
    score can silently cover only part of the dataset.

    Args:
        coverage: Mapping of metric name to ``{"scored": n, "total": n}``.
    """
    for name, counts in coverage.items():
        if counts["scored"] < counts["total"]:
            logger.warning(
                "RAGAS metric '%s' is based on %d of %d examples; the rest failed to score.",
                name,
                counts["scored"],
                counts["total"],
            )


class RAGASMetrics:
    """Wrapper for RAGAS metrics that works with agentic RAG evaluation."""

    def __init__(
        self,
        llm: Any | None = None,
        embeddings: Any | None = None,
        run_config: Any | None = None,
    ):
        """Initialize RAGAS metrics calculator.

        Args:
            llm: Optional LLM for RAGAS to use. If None, RAGAS will use defaults.
            run_config: Optional ``ragas.run_config.RunConfig`` (concurrency, timeouts, retries).
                If None, it is built from ``RAGAS_MAX_WORKERS`` / ``RAGAS_TIMEOUT`` /
                ``RAGAS_MAX_RETRIES`` when set, otherwise RAGAS defaults apply. Lower the worker
                count and raise the timeout when the judge LLM is rate limited, so that queued
                calls do not time out into NaN scores.
            embeddings: Optional embeddings model. If None, RAGAS will use defaults.
                Note: RAGAS 0.4+ expects embeddings with embed_query() method.
                LangChain OpenAIEmbeddings may not be compatible - pass None to use RAGAS defaults.
        """
        # RAGAS 0.4+ has compatibility issues with LangChain embeddings
        # Use LangchainEmbeddingsWrapper to make LangChain embeddings compatible
        if embeddings is not None:
            # Check if it's a native RAGAS embeddings type (from ragas.embeddings)
            embeddings_module = type(embeddings).__module__
            embeddings_class = type(embeddings).__name__

            if "ragas" in embeddings_module.lower():
                # Native RAGAS embeddings - use directly
                self.embeddings = embeddings
                logger.info("Using native RAGAS embeddings: %s", embeddings_class)
            # Check if it's already wrapped (from evaluation_pipeline)
            # Wrapped embeddings have embed_query method and are compatible
            elif hasattr(embeddings, "embed_query") and callable(
                getattr(embeddings, "embed_query", None)
            ):
                # Already wrapped or compatible embeddings (including LangchainEmbeddingsWrapper)
                self.embeddings = embeddings
                if LANGCHAIN_EMBEDDINGS_WRAPPER_AVAILABLE and isinstance(
                    embeddings, LangchainEmbeddingsWrapper
                ):
                    logger.info("Using wrapped LangChain embeddings for RAGAS compatibility")
            else:
                # Check if it's a LangChain embeddings - wrap it for compatibility
                from langchain_core.embeddings import Embeddings as LangChainEmbeddings

                if isinstance(embeddings, LangChainEmbeddings):
                    # Wrap LangChain embeddings with RAGAS wrapper for compatibility
                    if (
                        LANGCHAIN_EMBEDDINGS_WRAPPER_AVAILABLE
                        and LangchainEmbeddingsWrapper is not None
                    ):
                        try:
                            wrapped = LangchainEmbeddingsWrapper(embeddings)
                            # Verify the wrapped object has embed_query method
                            if hasattr(wrapped, "embed_query") and callable(
                                getattr(wrapped, "embed_query", None)
                            ):
                                self.embeddings = wrapped
                                logger.info(
                                    "Using LangchainEmbeddingsWrapper for RAGAS compatibility"
                                )
                            else:
                                logger.warning(
                                    "Wrapped embeddings do not have embed_query method, "
                                    "using RAGAS defaults"
                                )
                                self.embeddings = None
                        except Exception as e:
                            logger.warning("Could not wrap LangChain embeddings: %s", e)
                            logger.info("Using RAGAS default embeddings instead")
                            self.embeddings = None
                    else:
                        # Fall back to None to use RAGAS defaults
                        logger.warning(
                            "LangchainEmbeddingsWrapper not available, using RAGAS defaults"
                        )
                        self.embeddings = None
                else:
                    # Unknown embeddings type - use RAGAS defaults
                    logger.warning(
                        "Unknown embeddings type (%s), using RAGAS defaults", embeddings_class
                    )
                    self.embeddings = None
        else:
            # No embeddings provided - RAGAS will use defaults (requires OpenAI API key)
            # For local models, we should provide embeddings
            logger.warning(
                "No embeddings provided. RAGAS will use default OpenAI embeddings (requires API key)"
            )
            self.embeddings = None

        # Wrap LLM to override temperature for models that don't support it (e.g., gpt-5-nano)
        # RAGAS internally sets temperature=0.01, which gpt-5-nano doesn't support
        if llm is not None:
            model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None)
            if model_name == "gpt-5-nano":
                self.llm = TemperatureOverrideLLM(llm, model_name)
            else:
                self.llm = llm
        else:
            self.llm = None

        self.run_config = run_config or self._run_config_from_env()

    @staticmethod
    def _run_config_from_env() -> Any | None:
        """Build a RAGAS RunConfig from RAGAS_* environment variables, if any are set."""
        names = {
            "max_workers": "RAGAS_MAX_WORKERS",
            "timeout": "RAGAS_TIMEOUT",
            "max_retries": "RAGAS_MAX_RETRIES",
        }
        values = {key: int(os.environ[var]) for key, var in names.items() if os.getenv(var)}
        if not values:
            return None
        from ragas.run_config import RunConfig

        return RunConfig(**values)

    def _evaluate_kwargs(self) -> dict[str, Any]:
        """Extra keyword arguments for ``ragas.evaluate`` (currently only ``run_config``)."""
        return {"run_config": self.run_config} if self.run_config is not None else {}

    def calculate_metrics(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: list[str] | None = None,
        metrics: list[str] | None = None,
    ) -> dict[str, Any]:
        """Calculate RAGAS metrics for a batch of examples.

        Args:
            questions: List of questions.
            answers: List of generated answers.
            contexts: List of context lists (one per question).
            ground_truths: Optional list of ground truth answers.
            metrics: Optional list of metric names to calculate.
                Defaults to all available metrics.

        Returns:
            Dictionary with metric scores and detailed results.
        """
        # Prepare dataset for RAGAS

        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
        }

        # Add ground truth if provided
        if ground_truths:
            data["ground_truth"] = ground_truths

        # Convert to RAGAS Dataset format
        dataset = Dataset.from_dict(data)

        # Select metrics to calculate
        # With LangchainEmbeddingsWrapper, answer_relevancy should now work
        # NOTE: context_recall requires ground_truths, so only include it if ground_truths are provided
        if metrics is None:
            # Calculate all metrics including answer_relevancy
            metrics_to_calculate = [
                faithfulness,
                answer_relevancy,
                context_precision,
            ]
            # Only add context_recall if ground_truths are provided
            if ground_truths is not None:
                metrics_to_calculate.append(context_recall)
            # Add context_utilization if available
            if context_utilization is not None:
                metrics_to_calculate.append(context_utilization)
        else:
            metric_map = {
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "context_precision": context_precision,
            }
            # Only include context_recall if ground_truths are provided
            if ground_truths is not None:
                metric_map["context_recall"] = context_recall
            if context_utilization is not None:
                metric_map["context_utilization"] = context_utilization
            metrics_to_calculate = [metric_map[m] for m in metrics if m in metric_map]

        # Calculate all metrics including answer_relevancy
        # With LangchainEmbeddingsWrapper, embeddings should now be compatible
        embeddings_to_use = self.embeddings if self.embeddings is not None else None

        # Validate embeddings if answer_relevancy is being calculated
        if metrics is None or "answer_relevancy" in metrics:
            if embeddings_to_use is None:
                logger.warning(
                    "No embeddings provided for RAGAS. answer_relevancy requires embeddings. "
                    "RAGAS will attempt to use default embeddings (requires OpenAI API key)."
                )
            elif not hasattr(embeddings_to_use, "embed_query"):
                logger.error(
                    f"Embeddings object ({type(embeddings_to_use).__name__}) does not have "
                    "embed_query() method. answer_relevancy will fail. "
                    "Using RAGAS default embeddings instead."
                )
                # Don't use incompatible embeddings - let RAGAS use defaults
                embeddings_to_use = None

        # Define metric_names early so it's available for both batched and non-batched paths
        # NOTE: Only include context_recall if ground_truths are provided
        if metrics is None:
            metric_names = ["faithfulness", "answer_relevancy", "context_precision"]
            if ground_truths is not None:
                metric_names.append("context_recall")
            if context_utilization is not None:
                metric_names.append("context_utilization")
        else:
            # Filter out context_recall if ground_truths are not provided
            metric_names = [
                m for m in metrics if m != "context_recall" or ground_truths is not None
            ]

        # Performance optimization: For large datasets, calculate metrics in batches
        # This helps with timeout issues and memory usage
        # Adaptive batch sizing: larger batches for larger datasets
        total_examples = len(questions)
        if total_examples <= 20:
            batch_size = total_examples  # Process all at once for small datasets
        elif total_examples <= 100:
            batch_size = 25  # Medium batch size
        else:
            batch_size = 50  # Larger batch size for large datasets

        # Number of parallel batch workers (process multiple batches concurrently)
        max_batch_workers = 3

        # Per-metric coverage: how many examples each score is actually based on
        coverage: dict[str, dict[str, int]] = {}

        if total_examples > batch_size:
            # Process in batches for better performance and error handling
            all_scores = {}
            batch_results = []

            # Prepare all batches
            batch_datasets = []
            for i in range(0, total_examples, batch_size):
                batch_end = min(i + batch_size, total_examples)
                batch_questions = questions[i:batch_end]
                batch_answers = answers[i:batch_end]
                batch_contexts = contexts[i:batch_end]
                batch_ground_truths = ground_truths[i:batch_end] if ground_truths else None

                batch_data = {
                    "question": batch_questions,
                    "answer": batch_answers,
                    "contexts": batch_contexts,
                }
                if batch_ground_truths:
                    batch_data["ground_truth"] = batch_ground_truths

                batch_dataset = Dataset.from_dict(batch_data)
                batch_datasets.append((i // batch_size, batch_dataset))

            # Process batches in parallel
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def evaluate_batch(batch_idx: int, batch_dataset: Dataset) -> tuple[int, Any]:
                """Evaluate a single batch and return (batch_idx, result)."""
                try:
                    batch_result = evaluate(
                        batch_dataset,
                        metrics=metrics_to_calculate,
                        llm=self.llm if self.llm is not None else None,
                        embeddings=embeddings_to_use,
                        **self._evaluate_kwargs(),
                    )
                    return (batch_idx, batch_result)
                except Exception as e:
                    error_msg = str(e).lower()
                    if "timeout" in error_msg or "timed out" in error_msg:
                        logger.warning("RAGAS batch %d timed out. Skipping batch.", batch_idx + 1)
                        return (batch_idx, None)
                    elif "embed_query" in error_msg or "embedding" in error_msg:
                        logger.error(
                            "RAGAS batch %d failed due to embedding error: %s. "
                            "This will cause answer_relevancy to fail. "
                            "Check that embeddings are properly wrapped for RAGAS.",
                            batch_idx + 1,
                            e,
                        )
                        return (batch_idx, None)
                    else:
                        logger.warning("RAGAS batch %d failed: %s", batch_idx + 1, e)
                        return (batch_idx, None)

            # Process batches in parallel
            with ThreadPoolExecutor(max_workers=max_batch_workers) as executor:
                futures = {
                    executor.submit(evaluate_batch, batch_idx, batch_dataset): batch_idx
                    for batch_idx, batch_dataset in batch_datasets
                }

                # Collect results as they complete
                batch_results_dict = {}
                for future in as_completed(futures):
                    batch_idx, batch_result = future.result()
                    if batch_result is not None:
                        batch_results_dict[batch_idx] = batch_result

                # Sort by batch index to maintain order
                batch_results = [batch_results_dict[i] for i in sorted(batch_results_dict.keys())]

            # Aggregate batch results
            if batch_results:
                # Extract scores from all batches and average
                for metric_name in metric_names:
                    metric_scores = []
                    for batch_result in batch_results:
                        try:
                            if hasattr(batch_result, "to_pandas"):
                                df = batch_result.to_pandas()
                                if metric_name in df.columns:
                                    # Only include non-NaN values
                                    valid_scores = df[metric_name].dropna().tolist()
                                    metric_scores.extend(valid_scores)
                        except Exception as e:
                            logger.debug("Could not extract %s from batch: %s", metric_name, e)
                    coverage[metric_name] = {"scored": len(metric_scores), "total": total_examples}
                    if metric_scores:
                        all_scores[metric_name] = sum(metric_scores) / len(metric_scores)
                    else:
                        # No valid scores for this metric - it failed in all batches
                        logger.error(
                            f"Metric '{metric_name}' failed in all batches - no valid scores. "
                            "This usually indicates an embedding or LLM error. "
                            "Check logs for embedding-related errors."
                        )
                        all_scores[metric_name] = (
                            None  # Use None instead of 0.0 to indicate failure
                        )

                failed_batches = len(batch_datasets) - len(batch_results)
                if failed_batches:
                    logger.warning(
                        "%d of %d RAGAS batches failed and were dropped; scores cover only the "
                        "remaining examples.",
                        failed_batches,
                        len(batch_datasets),
                    )
                _warn_incomplete_coverage(coverage)
                return {
                    "scores": all_scores,
                    "results": batch_results,
                    "dataset_size": total_examples,
                    "batched": True,
                    "failed_batches": failed_batches,
                    "coverage": coverage,
                }
            else:
                raise RuntimeError("All RAGAS metric batches failed")
        else:
            # Small dataset - process all at once
            # RAGAS evaluate can be slow with local models, so we wrap it with error handling
            # The LLM timeout is already set in the LLM instance, but we add extra error handling
            try:
                results = evaluate(
                    dataset,
                    metrics=metrics_to_calculate,
                    llm=self.llm if self.llm is not None else None,
                    embeddings=embeddings_to_use,
                    **self._evaluate_kwargs(),
                )
            except Exception as e:
                # If evaluation fails (e.g., timeout), try to get partial results
                error_msg = str(e).lower()
                if "timeout" in error_msg or "timed out" in error_msg:
                    logger.warning(
                        "RAGAS evaluation timed out. This may be due to slow LLM responses."
                    )
                    logger.info("Consider increasing LLM timeout or using a faster model.")
                    # Re-raise to let caller handle it
                raise

        # Extract scores from RAGAS results
        scores = {}
        # metric_names was already defined at the start of the method

        # RAGAS 0.4+ returns a Result object - try to_pandas() first (most reliable)
        if hasattr(results, "to_pandas"):
            try:
                import pandas as pd

                df = results.to_pandas()
                for col in metric_names:
                    if col in df.columns:
                        coverage[col] = {"scored": int(df[col].notna().sum()), "total": len(df)}
                        mean_val = df[col].mean()
                        if pd.isna(mean_val):
                            # Check if all values are NaN (metric failed completely)
                            non_null_count = df[col].notna().sum()
                            if non_null_count == 0:
                                logger.error(
                                    f"Metric '{col}' failed completely - all values are NaN. "
                                    "This usually indicates an embedding or LLM error. "
                                    "Check logs for embedding-related errors."
                                )
                                scores[col] = None  # Use None instead of 0.0 to indicate failure
                            else:
                                # Some values are valid, but mean is NaN (shouldn't happen)
                                logger.warning(
                                    f"Metric '{col}' has NaN mean but {non_null_count} valid values. "
                                    "Using mean of valid values."
                                )
                                scores[col] = float(df[col].dropna().mean())
                        else:
                            scores[col] = float(mean_val)
            except Exception as e:
                logger.warning(f"Could not extract from pandas: {e}")

        # If pandas extraction didn't work, try other methods
        if not scores:
            try:
                # Try accessing as Result object
                if hasattr(results, "scores"):
                    result_scores = results.scores
                    if isinstance(result_scores, dict):
                        for metric_name in metric_names:
                            if metric_name in result_scores:
                                scores[metric_name] = result_scores[metric_name]
                    else:
                        # Try as attributes
                        for metric_name in metric_names:
                            if hasattr(result_scores, metric_name):
                                scores[metric_name] = getattr(result_scores, metric_name)
                elif isinstance(results, dict):
                    # Direct dict access
                    for metric_name in metric_names:
                        if metric_name in results:
                            scores[metric_name] = results[metric_name]
                else:
                    # Try direct attribute access
                    for metric_name in metric_names:
                        if hasattr(results, metric_name):
                            scores[metric_name] = getattr(results, metric_name)
            except Exception as e:
                logger.warning("Error extracting scores: %s", e)

        _warn_incomplete_coverage(coverage)
        return {
            "scores": scores,
            "results": results,
            "dataset_size": len(questions),
            "coverage": coverage,
        }

    def calculate_faithfulness(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
    ) -> dict[str, float]:
        """Calculate faithfulness metric.

        Measures how grounded the answer is in the retrieved context.

        Args:
            questions: List of questions.
            answers: List of generated answers.
            contexts: List of context lists.

        Returns:
            Dictionary with faithfulness scores per example and average.
        """
        results = self.calculate_metrics(
            questions=questions,
            answers=answers,
            contexts=contexts,
            metrics=["faithfulness"],
        )
        return {
            "scores": results["results"]["faithfulness"],
            "average": results["scores"]["faithfulness"],
        }

    def calculate_answer_relevancy(
        self,
        questions: list[str],
        answers: list[str],
    ) -> dict[str, float]:
        """Calculate answer relevancy metric.

        Measures how relevant the answer is to the question.

        Args:
            questions: List of questions.
            answers: List of generated answers.

        Returns:
            Dictionary with answer relevancy scores per example and average.
        """
        # Answer relevancy doesn't need contexts
        results = self.calculate_metrics(
            questions=questions,
            answers=answers,
            contexts=[[]] * len(questions),  # Empty contexts
            metrics=["answer_relevancy"],
        )
        return {
            "scores": results["results"]["answer_relevancy"],
            "average": results["scores"]["answer_relevancy"],
        }

    def calculate_context_precision(
        self,
        questions: list[str],
        contexts: list[list[str]],
        ground_truths: list[str] | None = None,
    ) -> dict[str, float]:
        """Calculate context precision metric.

        Measures the precision of retrieved contexts.

        Args:
            questions: List of questions.
            contexts: List of context lists.
            ground_truths: Optional ground truth answers for better precision.

        Returns:
            Dictionary with context precision scores per example and average.
        """
        results = self.calculate_metrics(
            questions=questions,
            answers=[""] * len(questions),  # Dummy answers
            contexts=contexts,
            ground_truths=ground_truths,
            metrics=["context_precision"],
        )
        return {
            "scores": results["results"]["context_precision"],
            "average": results["scores"]["context_precision"],
        }

    def calculate_context_recall(
        self,
        questions: list[str],
        contexts: list[list[str]],
        ground_truths: list[str],
    ) -> dict[str, float]:
        """Calculate context recall metric.

        Measures whether all necessary information was retrieved.

        Args:
            questions: List of questions.
            contexts: List of context lists.
            ground_truths: Ground truth answers (required for recall).

        Returns:
            Dictionary with context recall scores per example and average.
        """
        results = self.calculate_metrics(
            questions=questions,
            answers=[""] * len(questions),  # Dummy answers
            contexts=contexts,
            ground_truths=ground_truths,
            metrics=["context_recall"],
        )
        return {
            "scores": results["results"]["context_recall"],
            "average": results["scores"]["context_recall"],
        }

    def calculate_context_utilization(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
    ) -> dict[str, float]:
        """Calculate context utilization metric.

        Measures how well the retrieved context is used in the answer.

        Args:
            questions: List of questions.
            answers: List of generated answers.
            contexts: List of context lists.

        Returns:
            Dictionary with context utilization scores per example and average.
        """
        results = self.calculate_metrics(
            questions=questions,
            answers=answers,
            contexts=contexts,
            metrics=["context_utilization"],
        )
        return {
            "scores": results["results"]["context_utilization"],
            "average": results["scores"]["context_utilization"],
        }

    def calculate_all_metrics(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Calculate all available RAGAS metrics.

        Args:
            questions: List of questions.
            answers: List of generated answers.
            contexts: List of context lists.
            ground_truths: Optional ground truth answers.

        Returns:
            Dictionary with all metric scores.
        """
        return self.calculate_metrics(
            questions=questions,
            answers=answers,
            contexts=contexts,
            ground_truths=ground_truths,
        )
