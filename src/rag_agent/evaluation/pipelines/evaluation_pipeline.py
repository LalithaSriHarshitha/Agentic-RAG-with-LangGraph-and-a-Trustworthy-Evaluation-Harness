"""Main evaluation pipeline orchestrator for RAG agent evaluation.

This module provides a comprehensive evaluation pipeline that orchestrates
dataset loading, agent execution, metric calculation, and result storage.
"""

import asyncio
import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from ...agent import RAGAgent
from ..datasets.base_loader import BaseDatasetLoader
from ..exceptions import (
    EvaluationAbortedError,
)
from ..metrics.multi_hop_metrics import MultiHopMetrics
from ..metrics.ragas_metrics import RAGASMetrics
from ..metrics.workflow_metrics import WorkflowMetrics
from ..monitoring.health_monitor import HealthMonitor
from ..tracing.multi_hop_tracer import MultiHopTracer
from ..tracing.workflow_tracer import WorkflowTracer
from ..tracking.experiment_tracker import ExperimentTracker
from ..tracking.langsmith_tracker import (
    LangSmithExperimentTracker,
    create_tracker,
)

logger = logging.getLogger(__name__)


def default_progress_callback(current: int, total: int, message: str) -> None:
    """Default progress callback that prints to stdout.

    Args:
        current: Current progress count.
        total: Total count.
        message: Progress message.
    """
    percent = (current / total) * 100 if total > 0 else 0
    bar_length = 30
    filled = int(bar_length * current / total) if total > 0 else 0
    bar = "=" * filled + "-" * (bar_length - filled)
    print(f"\r[{bar}] {percent:5.1f}% | {message}", end="", flush=True)
    if current == total:
        print()  # Newline when complete


def extract_contexts_from_tool_message(content: str) -> list[str]:
    """Extract context documents from ToolMessage content.

    Handles multiple formats:
    1. Standard format: Documents separated by double newlines
    2. Subquery map format: Documents tagged with "=== Evidence for: ... ===" headers
       and separated by "---"

    Args:
        content: The ToolMessage content string.

    Returns:
        List of extracted context document strings.
    """
    if not content:
        return []

    contexts = []

    # Check if this is subquery map format (has evidence headers)
    if "=== Evidence for:" in content:
        # Split on the separator used between subquery results
        sections = re.split(r"\n\n---\n\n", content)

        for section in sections:
            section = section.strip()
            if not section:
                continue

            # Remove the evidence header if present
            # Pattern: === Evidence for: <question> ===\n
            header_match = re.match(r"^=== Evidence for: .+? ===\n", section)
            if header_match:
                section = section[header_match.end() :]

            # Now split the remaining content into individual documents
            # Documents are typically separated by double newlines
            docs = section.split("\n\n")
            for doc in docs:
                doc = doc.strip()
                # Skip empty strings and separators
                if doc and doc != "---":
                    contexts.append(doc)
    else:
        # Standard format: just split on double newlines
        docs = content.split("\n\n")
        for doc in docs:
            doc = doc.strip()
            if doc:
                contexts.append(doc)

    return contexts


class EvaluationPipeline:
    """Main evaluation pipeline orchestrator."""

    def __init__(
        self,
        agent: RAGAgent,
        tracker: ExperimentTracker | None = None,
        ragas_metrics: RAGASMetrics | None = None,
        workflow_metrics: WorkflowMetrics | None = None,
        multi_hop_metrics: MultiHopMetrics | None = None,
        enable_ragas: bool = True,
        enable_workflow: bool = True,
        enable_multi_hop: bool = False,
        enable_health_monitoring: bool = True,
        health_monitor: HealthMonitor | None = None,
        tracker_type: str = "file",
        langsmith_project: str | None = None,
        langsmith_api_key: str | None = None,
        eval_llm_provider: str | None = None,
        eval_llm_model: str | None = None,
        context_fallback: str = "use",
    ):
        """Initialize evaluation pipeline.

        Args:
            agent: The RAG agent to evaluate.
            tracker: Optional experiment tracker. If None, creates based on tracker_type.
            ragas_metrics: Optional RAGAS metrics calculator.
            workflow_metrics: Optional workflow metrics calculator.
            multi_hop_metrics: Optional multi-hop metrics calculator.
            enable_ragas: Whether to calculate RAGAS metrics.
            enable_workflow: Whether to calculate workflow metrics.
            enable_multi_hop: Whether to calculate multi-hop metrics.
            enable_health_monitoring: Whether to enable health monitoring and early exit.
            health_monitor: Optional health monitor. If None and enabled, creates default.
            tracker_type: Type of tracker to use: "file" (default) or "langsmith".
            langsmith_project: LangSmith project name (only for langsmith tracker).
            langsmith_api_key: LangSmith API key (only for langsmith tracker).
            eval_llm_provider: Optional LLM provider for RAGAS evaluation (e.g., "openai").
                If provided, this LLM will be used for RAGAS metrics instead of agent's LLM.
            eval_llm_model: Optional LLM model name for RAGAS evaluation (e.g., "gpt-5-nano").
                Requires eval_llm_provider to be set.
            context_fallback: What to do when the agent retrieved no contexts for a query.
                ``"use"`` (default, backward compatible) grades the answer against the dataset's
                gold contexts, which makes context-based metrics optimistic for answers given
                without retrieval. ``"exclude"`` leaves such queries out of the RAGAS metrics
                (they still count towards workflow metrics) and reports them separately.

        Raises:
            ValueError: If ``context_fallback`` is not ``"use"`` or ``"exclude"``.
        """
        if context_fallback not in ("use", "exclude"):
            raise ValueError(
                f"context_fallback must be 'use' or 'exclude', got {context_fallback!r}"
            )
        self.context_fallback = context_fallback
        self.agent = agent
        self.eval_llm_provider = eval_llm_provider
        self.eval_llm_model = eval_llm_model

        # Initialize tracker based on type
        if tracker:
            self.tracker = tracker
        else:
            self.tracker = create_tracker(
                tracker_type=tracker_type,
                langsmith_project=langsmith_project,
                langsmith_api_key=langsmith_api_key,
            )
        self.tracker_type = tracker_type

        # Initialize metrics calculators
        if enable_ragas:
            self.judge_info: dict[str, Any] = {"llm_source": "external"}
            self.ragas_metrics = ragas_metrics or self._create_ragas_metrics()
        else:
            self.ragas_metrics = None

        self.workflow_metrics = workflow_metrics or WorkflowMetrics() if enable_workflow else None
        self.multi_hop_metrics = (
            multi_hop_metrics or MultiHopMetrics() if enable_multi_hop else None
        )

        # Initialize tracers
        self.workflow_tracer = WorkflowTracer() if enable_workflow else None
        self.multi_hop_tracer = MultiHopTracer() if enable_multi_hop else None

        self.enable_ragas = enable_ragas
        self.enable_workflow = enable_workflow
        self.enable_multi_hop = enable_multi_hop

        # Initialize health monitoring
        self.enable_health_monitoring = enable_health_monitoring
        if enable_health_monitoring:
            self.health_monitor = health_monitor or HealthMonitor()
        else:
            self.health_monitor = None

    def _create_ragas_metrics(self) -> RAGASMetrics:
        """Create RAGAS metrics with proper embeddings and LLM."""
        embeddings_for_ragas = None
        llm_for_ragas = None

        # First, try to extract embeddings from agent's retriever (before checking eval LLM)
        # This ensures we have the same embeddings used for retrieval
        try:
            from langchain_core.embeddings import Embeddings

            from ...llm_providers import wrap_langchain_embeddings_for_ragas

            # Try to get embeddings from agent's retriever
            if hasattr(self.agent, "retriever"):
                retriever = self.agent.retriever

                # Check if it's a HybridRetriever (has dense_retriever attribute)
                if hasattr(retriever, "dense_retriever"):
                    # For hybrid retrieval, get embeddings from dense_retriever
                    dense_retriever = retriever.dense_retriever
                    if hasattr(dense_retriever, "vectorstore"):
                        vectorstore = dense_retriever.vectorstore
                        if hasattr(vectorstore, "embeddings"):
                            embeddings = vectorstore.embeddings
                            # Use native RAGAS embeddings when possible
                            if isinstance(embeddings, Embeddings):
                                try:
                                    wrapped = wrap_langchain_embeddings_for_ragas(embeddings)
                                    # Verify wrapped embeddings have embed_query
                                    if hasattr(wrapped, "embed_query") and callable(
                                        getattr(wrapped, "embed_query", None)
                                    ):
                                        embeddings_for_ragas = wrapped
                                        logger.info(
                                            "Extracted embeddings from hybrid retriever for RAGAS"
                                        )
                                    else:
                                        logger.warning(
                                            "Wrapped embeddings do not have embed_query, "
                                            "RAGAS will use defaults"
                                        )
                                        embeddings_for_ragas = None
                                except Exception as e:
                                    logger.warning(
                                        f"Could not wrap embeddings from hybrid retriever: {e}. "
                                        "RAGAS will use defaults"
                                    )
                                    embeddings_for_ragas = None
                # Check if it's a regular retriever with vectorstore
                elif hasattr(retriever, "vectorstore"):
                    vectorstore = retriever.vectorstore
                    if hasattr(vectorstore, "embeddings"):
                        embeddings = vectorstore.embeddings
                        # Use native RAGAS embeddings when possible
                        if isinstance(embeddings, Embeddings):
                            try:
                                wrapped = wrap_langchain_embeddings_for_ragas(embeddings)
                                # Verify wrapped embeddings have embed_query
                                if hasattr(wrapped, "embed_query") and callable(
                                    getattr(wrapped, "embed_query", None)
                                ):
                                    embeddings_for_ragas = wrapped
                                    logger.info("Extracted embeddings from retriever for RAGAS")
                                else:
                                    logger.warning(
                                        "Wrapped embeddings do not have embed_query, "
                                        "RAGAS will use defaults"
                                    )
                                    embeddings_for_ragas = None
                            except Exception as e:
                                logger.warning(
                                    f"Could not wrap embeddings from retriever: {e}. "
                                    "RAGAS will use defaults"
                                )
                                embeddings_for_ragas = None
        except Exception as e:
            logger.warning(f"Could not extract embeddings from agent retriever: {e}")

        # If embeddings not found and we have eval LLM provider, try to create embeddings
        # Use same provider/model as eval LLM for consistency
        if embeddings_for_ragas is None and self.eval_llm_provider:
            try:
                from ...llm_providers import create_ragas_embeddings

                # Set appropriate embedding model for each provider
                if self.eval_llm_provider == "openai":
                    embeddings_model = "text-embedding-3-small"
                elif self.eval_llm_provider == "ollama":
                    embeddings_model = "mxbai-embed-large"  # Default Ollama embedding model
                else:
                    embeddings_model = None  # Use provider defaults
                embeddings_for_ragas = create_ragas_embeddings(
                    provider=self.eval_llm_provider,
                    model_name=embeddings_model,
                )
                logger.info(
                    f"Created embeddings for RAGAS using eval LLM provider: {self.eval_llm_provider}"
                )
            except Exception as e:
                logger.warning(f"Could not create embeddings from eval LLM provider: {e}")

        llm_source = None
        judge_fallback = False

        # Use eval LLM if provided, otherwise use agent LLM
        if self.eval_llm_provider and self.eval_llm_model:
            try:
                from ...llm_providers import get_llm_from_config

                # gpt-5-nano only supports default temperature (1.0), not custom values
                # For other models, use low temperature for evaluation
                if self.eval_llm_model == "gpt-5-nano":
                    # Don't set temperature - let it use default (1.0)
                    llm_for_ragas = get_llm_from_config(
                        provider=self.eval_llm_provider,
                        model_name=self.eval_llm_model,
                        temperature=None,  # Use default for gpt-5-nano
                    )
                else:
                    llm_for_ragas = get_llm_from_config(
                        provider=self.eval_llm_provider,
                        model_name=self.eval_llm_model,
                        temperature=0,  # Low temperature for evaluation
                    )
                llm_source = "eval_llm"
                logger.info(
                    f"Using eval LLM for RAGAS: {self.eval_llm_provider}/{self.eval_llm_model}"
                )
            except Exception as e:
                logger.warning(
                    f"Could not create eval LLM for RAGAS: {e}, falling back to agent LLM. "
                    "Scores are NOT comparable with runs graded by the configured eval LLM."
                )
                llm_for_ragas = None
                judge_fallback = True

        # If eval LLM not provided or failed, get LLM from agent
        if llm_for_ragas is None:
            # Try to get LLM from agent
            try:
                # First, check if agent has a model directly stored
                if hasattr(self.agent, "model") and self.agent.model is not None:
                    llm_for_ragas = self.agent.model
                    logger.info("Using LLM from agent.model for RAGAS")
                else:
                    # If model is None, recreate it using agent's parameters
                    # This happens when model is created inside build_rag_graph
                    if hasattr(self.agent, "model_provider") and hasattr(self.agent, "model_name"):
                        from ...llm_providers import get_llm_from_config

                        llm_kwargs = getattr(self.agent, "llm_kwargs", {}).copy()
                        # Ensure timeout is set for Ollama (default 120s for slower local models)
                        if self.agent.model_provider == "ollama" and "timeout" not in llm_kwargs:
                            llm_kwargs["timeout"] = 120.0
                        llm_for_ragas = get_llm_from_config(
                            provider=self.agent.model_provider,
                            model_name=self.agent.model_name,
                            temperature=getattr(self.agent, "temperature", 0),
                            max_tokens=getattr(self.agent, "max_tokens", None),
                            **llm_kwargs,
                        )
                        logger.info(
                            f"Recreated LLM from agent parameters for RAGAS (provider: {self.agent.model_provider})"
                        )
            except Exception as e:
                logger.warning(f"Could not extract LLM for RAGAS: {e}")

        if llm_for_ragas is None:
            llm_source = "ragas_default"
        elif llm_source is None:
            llm_source = "agent_fallback" if judge_fallback else "agent"
        self.judge_info = {
            "llm_source": llm_source,
            "llm": (
                (
                    getattr(llm_for_ragas, "model_name", None)
                    or getattr(llm_for_ragas, "model", None)
                    or type(llm_for_ragas).__name__
                )
                if llm_for_ragas is not None
                else None
            ),
            "fallback": judge_fallback,
            "configured_eval_llm": (
                f"{self.eval_llm_provider}/{self.eval_llm_model}" if self.eval_llm_model else None
            ),
            "embeddings_source": (
                "provided" if embeddings_for_ragas is not None else "ragas_default"
            ),
        }
        if llm_source == "ragas_default":
            logger.warning(
                "No LLM could be resolved for RAGAS; it will use its built-in default judge."
            )

        return RAGASMetrics(llm=llm_for_ragas, embeddings=embeddings_for_ragas)

    def _record_query_summary(self, summary: dict[str, int]) -> None:
        """Persist and log how many queries were scored versus failed or skipped.

        Args:
            summary: Counts with keys ``total``, ``scored``, ``failed`` and ``skipped``.
        """
        if hasattr(self.tracker, "set_query_summary"):
            self.tracker.set_query_summary(summary)
        fallback = summary.get("gold_context_fallback", 0)
        if fallback:
            logger.warning(
                f"{fallback}/{summary['scored']} scored queries retrieved no contexts and were "
                "graded against the dataset's gold contexts instead; context-based metrics "
                "(faithfulness, context precision/recall) are optimistic for those queries."
            )
        no_retrieval = summary.get("no_retrieval_excluded", 0)
        if no_retrieval:
            logger.warning(
                f"{no_retrieval}/{summary['total']} queries answered without retrieval and are "
                "excluded from RAGAS metrics (context_fallback='exclude')."
            )
        excluded = summary["failed"] + summary["skipped"]
        if excluded:
            logger.warning(
                f"{excluded}/{summary['total']} queries failed or were skipped and are excluded "
                f"from metrics; metrics are based on {summary['scored']} scored queries."
            )

    def _record_metric_coverage(self, coverage: dict[str, dict[str, int]]) -> None:
        """Persist per-metric coverage (examples scored vs. evaluated) with the experiment.

        Args:
            coverage: Mapping of metric name to ``{"scored": n, "total": n}``.
        """
        if coverage and hasattr(self.tracker, "set_metric_coverage"):
            self.tracker.set_metric_coverage(coverage)

    def _evaluate_single_query(
        self,
        example: Any,
        index: int,
        agent_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate a single query and return results.

        Args:
            example: Dataset example to evaluate.
            index: Example index for tracking.
            agent_config: Agent configuration dict.

        Returns:
            Dictionary with query results including answer, contexts, traces, etc.
        """
        import os

        from langchain_core.messages import HumanMessage, ToolMessage
        from langgraph.errors import GraphRecursionError

        result_data = {
            "index": index,
            "question": example.question,
            "answer": None,
            "contexts": [],
            "ground_truth": example.answer,
            "workflow_trace": None,
            "multi_hop_trace": None,
            "error": None,
            "skipped": False,
            "contexts_fallback": False,
            "no_retrieval": False,
        }

        try:
            result = self.agent.invoke(
                [HumanMessage(content=example.question)],
                config=agent_config,
            )
            answer = result["messages"][-1].content
            result_data["answer"] = answer

            # Record success in health monitor (thread-safe)
            if self.health_monitor:
                self.health_monitor.record_success(index)

        except GraphRecursionError as e:
            logger.warning(
                f"Query {index + 1} hit recursion limit ({agent_config.get('recursion_limit', 50)}). "
                f"Skipping: {example.question[:50]}..."
            )
            answer = f"[SKIPPED: Recursion limit exceeded for query: {example.question[:100]}]"
            result_data["answer"] = answer
            result_data["skipped"] = True
            result = {
                "messages": [
                    HumanMessage(content=example.question),
                    HumanMessage(content=answer),
                ]
            }

            if self.health_monitor:
                self.health_monitor.record_exception(e, index)
        except Exception as e:
            logger.error(f"Query {index + 1} failed with error: {e}")
            answer = f"[ERROR: {str(e)[:100]}]"
            result_data["answer"] = answer
            result_data["error"] = str(e)
            result = {
                "messages": [
                    HumanMessage(content=example.question),
                    HumanMessage(content=answer),
                ]
            }

            if self.health_monitor:
                self.health_monitor.record_exception(e, index)

        # Extract contexts
        debug_mode = os.getenv("DEBUG_RETRIEVAL")
        contexts = []

        if debug_mode:
            print(f"[DEBUG] Total messages in result: {len(result['messages'])}")
            for idx, msg in enumerate(result["messages"]):
                print(f"[DEBUG] Message {idx}: {type(msg).__name__}")

        for msg in result["messages"]:
            if isinstance(msg, ToolMessage):
                if hasattr(msg, "content") and msg.content:
                    if debug_mode:
                        doc_count_in_msg = msg.content.count("\n\n") + 1
                        print(
                            f"[DEBUG] ToolMessage content: {len(msg.content)} chars, {doc_count_in_msg} documents"
                        )
                        print(f"[DEBUG] First 200 chars: {msg.content[:200]}")

                    extracted = extract_contexts_from_tool_message(msg.content)
                    if debug_mode:
                        print(f"[DEBUG] Extracted {len(extracted)} contexts")
                    contexts.extend(extracted)

        logger.debug(f"Extracted {len(contexts)} contexts for example {index}")
        if not contexts:
            logger.warning(
                f"No contexts extracted for example {index}. "
                + (
                    "Excluding it from RAGAS metrics."
                    if self.context_fallback == "exclude"
                    else "Using example.contexts as fallback."
                )
            )
            if self.context_fallback == "exclude":
                # Do not grade against gold contexts; the query is left out of the RAGAS metrics
                contexts = []
                result_data["no_retrieval"] = True
            else:
                contexts = example.contexts if example.contexts else []
                # The answer will be scored against the dataset's gold contexts, not what was
                # actually retrieved
                result_data["contexts_fallback"] = bool(contexts)
        else:
            logger.debug(f"First context length: {len(contexts[0]) if contexts else 0} chars")

        result_data["contexts"] = contexts

        # Extract traces
        if self.workflow_tracer:
            instrumentation_trace = result.get("__execution_trace__")
            workflow_trace = self.workflow_tracer.extract_trace_from_messages(
                question=example.question,
                answer=answer,
                messages=result["messages"],
                metadata={"example_index": index},
                instrumentation_trace=instrumentation_trace,
            )
            if workflow_trace:
                result_data["workflow_trace"] = workflow_trace

        if self.multi_hop_tracer and self.enable_multi_hop:
            multi_hop_trace = self.multi_hop_tracer.extract_trace_from_messages(
                question=example.question,
                answer=answer,
                messages=result["messages"],
                metadata={"example_index": index},
            )
            if multi_hop_trace:
                result_data["multi_hop_trace"] = multi_hop_trace

        return result_data

    async def _evaluate_single_query_async(
        self,
        example: Any,
        index: int,
        agent_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Async evaluate a single query and return results.

        Args:
            example: Dataset example to evaluate.
            index: Example index for tracking.
            agent_config: Agent configuration dict.

        Returns:
            Dictionary with query results including answer, contexts, traces, etc.
        """
        import os

        from langchain_core.messages import HumanMessage, ToolMessage
        from langgraph.errors import GraphRecursionError

        result_data = {
            "index": index,
            "question": example.question,
            "answer": None,
            "contexts": [],
            "ground_truth": example.answer,
            "workflow_trace": None,
            "multi_hop_trace": None,
            "error": None,
            "skipped": False,
            "contexts_fallback": False,
            "no_retrieval": False,
        }

        try:
            result = await self.agent.ainvoke(
                [HumanMessage(content=example.question)],
                config=agent_config,
            )
            answer = result["messages"][-1].content
            result_data["answer"] = answer

            # Record success in health monitor (thread-safe)
            if self.health_monitor:
                self.health_monitor.record_success(index)

        except GraphRecursionError as e:
            logger.warning(
                f"Query {index + 1} hit recursion limit ({agent_config.get('recursion_limit', 50)}). "
                f"Skipping: {example.question[:50]}..."
            )
            answer = f"[SKIPPED: Recursion limit exceeded for query: {example.question[:100]}]"
            result_data["answer"] = answer
            result_data["skipped"] = True
            result = {
                "messages": [
                    HumanMessage(content=example.question),
                    HumanMessage(content=answer),
                ]
            }

            if self.health_monitor:
                self.health_monitor.record_exception(e, index)
        except Exception as e:
            logger.error(f"Query {index + 1} failed with error: {e}")
            answer = f"[ERROR: {str(e)[:100]}]"
            result_data["answer"] = answer
            result_data["error"] = str(e)
            result = {
                "messages": [
                    HumanMessage(content=example.question),
                    HumanMessage(content=answer),
                ]
            }

            if self.health_monitor:
                self.health_monitor.record_exception(e, index)

        # Extract contexts
        debug_mode = os.getenv("DEBUG_RETRIEVAL")
        contexts = []

        if debug_mode:
            print(f"[DEBUG] Total messages in result: {len(result['messages'])}")
            for idx, msg in enumerate(result["messages"]):
                print(f"[DEBUG] Message {idx}: {type(msg).__name__}")

        for msg in result["messages"]:
            if isinstance(msg, ToolMessage):
                if hasattr(msg, "content") and msg.content:
                    if debug_mode:
                        doc_count_in_msg = msg.content.count("\n\n") + 1
                        print(
                            f"[DEBUG] ToolMessage content: {len(msg.content)} chars, {doc_count_in_msg} documents"
                        )
                        print(f"[DEBUG] First 200 chars: {msg.content[:200]}")

                    extracted = extract_contexts_from_tool_message(msg.content)
                    if debug_mode:
                        print(f"[DEBUG] Extracted {len(extracted)} contexts")
                    contexts.extend(extracted)

        logger.debug(f"Extracted {len(contexts)} contexts for example {index}")
        if not contexts:
            logger.warning(
                f"No contexts extracted for example {index}. "
                + (
                    "Excluding it from RAGAS metrics."
                    if self.context_fallback == "exclude"
                    else "Using example.contexts as fallback."
                )
            )
            if self.context_fallback == "exclude":
                # Do not grade against gold contexts; the query is left out of the RAGAS metrics
                contexts = []
                result_data["no_retrieval"] = True
            else:
                contexts = example.contexts if example.contexts else []
                # The answer will be scored against the dataset's gold contexts, not what was
                # actually retrieved
                result_data["contexts_fallback"] = bool(contexts)
        else:
            logger.debug(f"First context length: {len(contexts[0]) if contexts else 0} chars")

        result_data["contexts"] = contexts

        # Extract traces
        if self.workflow_tracer:
            instrumentation_trace = result.get("__execution_trace__")
            workflow_trace = self.workflow_tracer.extract_trace_from_messages(
                question=example.question,
                answer=answer,
                messages=result["messages"],
                metadata={"example_index": index},
                instrumentation_trace=instrumentation_trace,
            )
            if workflow_trace:
                result_data["workflow_trace"] = workflow_trace

        if self.multi_hop_tracer and self.enable_multi_hop:
            multi_hop_trace = self.multi_hop_tracer.extract_trace_from_messages(
                question=example.question,
                answer=answer,
                messages=result["messages"],
                metadata={"example_index": index},
            )
            if multi_hop_trace:
                result_data["multi_hop_trace"] = multi_hop_trace

        return result_data

    def run_evaluation(
        self,
        dataset: BaseDatasetLoader,
        experiment_name: str,
        max_examples: int | None = None,
        random_seed: int | None = None,
        randomize: bool = True,
        config: dict[str, Any] | None = None,
        progress_callback: Callable | None = None,
        enable_early_exit: bool = True,
        verbose_progress: bool = False,
        max_concurrent_queries: int = 4,
        query_rate_limit: float = 0.0,
    ) -> dict[str, Any]:
        """Run complete evaluation pipeline.

        Args:
            dataset: Dataset loader to evaluate on.
            experiment_name: Name for this experiment.
            max_examples: Maximum number of examples to evaluate.
            random_seed: Optional random seed for reproducible example selection.
                If None and randomize=True, uses system time for seed.
            randomize: Whether to randomize example order before selecting max_examples.
                Defaults to True to avoid local minima.
            config: Optional experiment configuration.
            progress_callback: Optional callback function for progress updates.
                Called with (current, total, message) arguments.
                If None and verbose_progress is True, uses default progress bar.
            enable_early_exit: Whether to enable early exit on critical health issues.
            verbose_progress: Whether to print progress to stdout if no callback provided.
            max_concurrent_queries: Maximum number of queries to process in parallel.
                Defaults to 4. Set to 1 for sequential processing.
            query_rate_limit: Delay in seconds between starting queries (for API rate limiting).
                Defaults to 0.0 (no delay).

        Returns:
            Dictionary with complete experiment results and metrics.

        Raises:
            EvaluationAbortedError: If evaluation is aborted due to critical health issues.
        """
        logger.info(f"Starting evaluation: {experiment_name}")

        # Use default progress callback if verbose mode and no callback provided
        if progress_callback is None and verbose_progress:
            progress_callback = default_progress_callback

        # Reset health monitor for new evaluation
        if self.health_monitor:
            self.health_monitor.reset()

        # Load dataset
        examples = dataset.get_examples()

        # Randomize if enabled
        if randomize:
            import random

            rng = random.Random(random_seed)  # None uses system time
            examples = examples.copy()
            rng.shuffle(examples)
            logger.info(f"Randomized {len(examples)} examples (seed: {random_seed})")

        if max_examples:
            examples = examples[:max_examples]
        logger.info(f"Loaded {len(examples)} examples from dataset")

        # Start experiment tracking
        exp_config = config or {}
        exp_config.update(
            {
                "dataset": dataset.__class__.__name__,
                "num_examples": len(examples),
                "enable_ragas": self.enable_ragas,
                "judge": getattr(self, "judge_info", None),
                "context_fallback": self.context_fallback,
                "enable_workflow": self.enable_workflow,
                "enable_multi_hop": self.enable_multi_hop,
            }
        )
        # Store randomization info for reproducibility
        if randomize:
            exp_config["random_seed"] = random_seed
            exp_config["randomized"] = True
        else:
            exp_config["randomized"] = False

        # Store eval LLM info if used
        if self.eval_llm_provider and self.eval_llm_model:
            exp_config["eval_llm_provider"] = self.eval_llm_provider
            exp_config["eval_llm_model"] = self.eval_llm_model

        experiment_id = self.tracker.start_experiment(experiment_name, exp_config)

        # Collect data for metrics
        questions = []
        answers = []
        contexts_list = []
        ground_truths = []
        workflow_traces = []
        multi_hop_traces = []
        processed = 0
        failed_count = 0
        skipped_count = 0
        fallback_count = 0
        no_retrieval_count = 0

        # Use recursion limit from config or default
        agent_config = {"recursion_limit": config.get("recursion_limit", 50) if config else 50}

        # Execute queries with progress tracking
        logger.info(
            f"Executing {len(examples)} queries "
            f"{'in parallel' if max_concurrent_queries > 1 else 'sequentially'} "
            f"(max_concurrent={max_concurrent_queries})..."
        )
        early_exit = False
        health_report = None

        # Pre-allocate result lists to maintain order
        results_by_index: dict[int, dict[str, Any]] = {}

        if max_concurrent_queries == 1:
            # Sequential processing (original behavior)
            for i, example in enumerate(examples):
                # Build progress message with health status
                if self.health_monitor:
                    status_line = self.health_monitor.format_status_line()
                    progress_msg = f"Processing query {i + 1}/{len(examples)} | {status_line}"
                else:
                    progress_msg = f"Processing query {i + 1}/{len(examples)}"

                if progress_callback:
                    progress_callback(i + 1, len(examples), progress_msg)

                logger.debug(f"Processing query {i + 1}: {example.question[:50]}...")

                result_data = self._evaluate_single_query(example, i, agent_config)
                results_by_index[i] = result_data

                # Check health and potentially exit early
                if self.health_monitor and enable_early_exit:
                    try:
                        self.health_monitor.check_and_raise_if_critical()
                    except EvaluationAbortedError as abort_error:
                        logger.error(f"Evaluation aborted: {abort_error.message}")
                        early_exit = True
                        health_report = abort_error.health_report
                        break
        else:
            # Parallel processing
            with ThreadPoolExecutor(max_workers=max_concurrent_queries) as executor:
                # Submit all queries
                futures = {}
                for i, example in enumerate(examples):
                    # Rate limiting: delay before submitting
                    if query_rate_limit > 0 and i > 0:
                        time.sleep(query_rate_limit)

                    future = executor.submit(self._evaluate_single_query, example, i, agent_config)
                    futures[future] = i

                # Collect results as they complete, maintaining order
                completed = 0
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        result_data = future.result()
                        results_by_index[index] = result_data
                        completed += 1

                        # Build progress message
                        if self.health_monitor:
                            status_line = self.health_monitor.format_status_line()
                            progress_msg = (
                                f"Completed {completed}/{len(examples)} queries | {status_line}"
                            )
                        else:
                            progress_msg = f"Completed {completed}/{len(examples)} queries"

                        if progress_callback:
                            progress_callback(completed, len(examples), progress_msg)

                        # Check health periodically (every 5 queries)
                        if self.health_monitor and enable_early_exit and completed % 5 == 0:
                            try:
                                self.health_monitor.check_and_raise_if_critical()
                            except EvaluationAbortedError as abort_error:
                                logger.error(f"Evaluation aborted: {abort_error.message}")
                                early_exit = True
                                health_report = abort_error.health_report
                                # Cancel remaining futures
                                for f in futures:
                                    if not f.done():
                                        f.cancel()
                                break
                    except Exception as e:
                        logger.error(f"Error processing query {index + 1}: {e}", exc_info=True)
                        # Create error result
                        results_by_index[index] = {
                            "index": index,
                            "question": examples[index].question,
                            "answer": f"[ERROR: {str(e)[:100]}]",
                            "contexts": [],
                            "ground_truth": examples[index].answer,
                            "workflow_trace": None,
                            "multi_hop_trace": None,
                            "error": str(e),
                            "skipped": False,
                        }

        # Process results in order
        for i in range(len(examples)):
            if i not in results_by_index:
                # Skip if query was cancelled or not completed
                continue

            result_data = results_by_index[i]
            processed += 1

            # Failed/skipped queries carry a placeholder answer ("[ERROR: ...]"). They must not be
            # scored as if they were real answers, so they are kept out of the metric inputs.
            scoreable = True
            if result_data.get("error"):
                failed_count += 1
                scoreable = False
            elif result_data.get("skipped"):
                skipped_count += 1
                scoreable = False

            if scoreable and result_data.get("contexts_fallback"):
                fallback_count += 1

            if scoreable and result_data.get("no_retrieval"):
                # context_fallback="exclude": answered without retrieval, so not RAGAS-scored
                no_retrieval_count += 1
            elif scoreable:
                questions.append(result_data["question"])
                answers.append(result_data["answer"])
                contexts_list.append(result_data["contexts"])
                ground_truths.append(result_data["ground_truth"])

            if scoreable:
                # Traces feed the workflow metrics, which are valid for answers given without
                # retrieval
                if result_data["workflow_trace"]:
                    workflow_traces.append(result_data["workflow_trace"])
                if result_data["multi_hop_trace"]:
                    multi_hop_traces.append(result_data["multi_hop_trace"])

            # Add to tracker (all queries are recorded, including failed ones)
            metadata = {"example_index": i}
            if scoreable and result_data.get("no_retrieval"):
                metadata["excluded_from_ragas"] = "no_retrieval"
            if not scoreable:
                metadata["excluded_from_metrics"] = (
                    "error" if result_data.get("error") else "skipped"
                )
            if result_data["workflow_trace"]:
                metadata["workflow_trace"] = result_data["workflow_trace"].to_dict()
            if result_data["multi_hop_trace"]:
                metadata["multi_hop_trace"] = result_data["multi_hop_trace"].to_dict()

            self.tracker.add_result(
                question=result_data["question"],
                answer=result_data["answer"],
                contexts=result_data["contexts"],
                ground_truth=result_data["ground_truth"],
                metadata=metadata,
            )
        # Get final health report if monitoring
        if self.health_monitor and not health_report:
            health_report = self.health_monitor.get_health_report()

        # Log query execution summary
        if self.health_monitor:
            logger.info(
                f"Query execution complete: {self.health_monitor.successful_queries} successful, "
                f"{self.health_monitor.failed_queries} failed"
            )
        else:
            logger.info(
                f"Query execution complete: {len(answers)} successful, "
                f"{failed_count + skipped_count} failed or skipped"
            )

        query_summary = {
            "total": processed,
            "scored": len(answers),
            "failed": failed_count,
            "skipped": skipped_count,
            "gold_context_fallback": fallback_count,
            "no_retrieval_excluded": no_retrieval_count,
        }
        self._record_query_summary(query_summary)

        # Calculate metrics
        all_metrics = {}
        metric_coverage: dict[str, dict[str, int]] = {}

        # RAGAS metrics
        if self.ragas_metrics and self.enable_ragas and not answers:
            logger.warning("No successfully answered queries to score; skipping RAGAS metrics.")
        elif self.ragas_metrics and self.enable_ragas:
            logger.info("Calculating RAGAS metrics...")
            try:
                # Check if ground truths are available and valid
                # Context recall requires ground truths, so we need to ensure they're passed
                valid_ground_truths = None
                if ground_truths and all(gt for gt in ground_truths):
                    valid_ground_truths = ground_truths
                elif ground_truths:
                    # Some ground truths might be empty - filter them out but keep the rest
                    # This allows context recall to be calculated for valid examples
                    logger.warning(
                        f"Some ground truths are empty. {sum(1 for gt in ground_truths if not gt)}/{len(ground_truths)} are empty."
                    )
                    # For now, pass None if any are empty to match current behavior
                    # TODO: Consider calculating context recall only for examples with valid ground truths
                    valid_ground_truths = None

                # Debug: Log what we're passing to RAGAS
                logger.info(
                    f"Passing to RAGAS: {len(questions)} questions, {len(contexts_list)} context lists, {len(valid_ground_truths) if valid_ground_truths else 0} ground truths"
                )
                if contexts_list:
                    logger.info(
                        f"First example: {len(contexts_list[0])} contexts, first context length: {len(contexts_list[0][0]) if contexts_list[0] else 0} chars"
                    )
                    if valid_ground_truths:
                        logger.info(f"First ground truth: {valid_ground_truths[0][:100]}...")

                ragas_results = self.ragas_metrics.calculate_all_metrics(
                    questions=questions,
                    answers=answers,
                    contexts=contexts_list,
                    ground_truths=valid_ground_truths,
                )
                ragas_scores = ragas_results.get("scores", {})
                coverage = ragas_results.get("coverage")
                if isinstance(coverage, dict):
                    metric_coverage.update(coverage)

                # Log what scores were extracted
                logger.info(f"RAGAS scores: {ragas_scores}")

                # Check for failed metrics (None values indicate failure)
                failed_metrics = [name for name, value in ragas_scores.items() if value is None]
                if failed_metrics:
                    logger.error(
                        f"RAGAS metrics failed: {failed_metrics}. "
                        "This usually indicates embedding or LLM errors. "
                        "Check logs above for details."
                    )

                # Check for suspiciously low answer_relevancy (0.0 might indicate failure)
                if "answer_relevancy" in ragas_scores:
                    ar_score = ragas_scores["answer_relevancy"]
                    if ar_score == 0.0:
                        logger.error(
                            "answer_relevancy is 0.0 - this likely indicates a calculation failure. "
                            "Check for embedding errors in the logs above. "
                            "answer_relevancy requires embeddings with embed_query() method."
                        )
                    elif ar_score is None:
                        logger.error(
                            "answer_relevancy failed completely - check embedding configuration."
                        )
                    else:
                        logger.info(f"Answer Relevancy: {ar_score:.4f}")

                if "context_recall" in ragas_scores:
                    logger.info(f"Context Recall: {ragas_scores['context_recall']}")
                else:
                    logger.warning(
                        f"context_recall not found in RAGAS scores. Ground truths provided: {valid_ground_truths is not None}"
                    )

                # Filter out None values before updating metrics (to avoid breaking downstream code)
                valid_ragas_scores = {k: v for k, v in ragas_scores.items() if v is not None}
                all_metrics.update(valid_ragas_scores)
                logger.info(f"RAGAS metrics calculated: {list(valid_ragas_scores.keys())}")
            except Exception as e:
                logger.error(f"Error calculating RAGAS metrics: {e}", exc_info=True)

        # Workflow metrics
        if self.workflow_metrics and self.enable_workflow and workflow_traces:
            logger.info("Calculating workflow metrics...")
            try:
                workflow_results = self.workflow_metrics.calculate_all_metrics(workflow_traces)
                workflow_scores = {}
                for metric_name, metric_data in workflow_results.items():
                    if isinstance(metric_data, dict):
                        for key in [
                            "accuracy",
                            "precision",
                            "rewriting_rate",
                            "avg_steps",
                            "avg_calls",
                        ]:
                            if key in metric_data:
                                workflow_scores[f"{metric_name}_{key}"] = metric_data[key]
                all_metrics.update(workflow_scores)
                logger.info(f"Workflow metrics calculated: {list(workflow_scores.keys())}")
            except Exception as e:
                logger.error(f"Error calculating workflow metrics: {e}", exc_info=True)

        # Multi-hop metrics
        if self.multi_hop_metrics and self.enable_multi_hop and multi_hop_traces:
            logger.info("Calculating multi-hop metrics...")
            try:
                multi_hop_results = self.multi_hop_metrics.calculate_all_metrics(multi_hop_traces)
                multi_hop_scores = {}
                for metric_name, metric_data in multi_hop_results.items():
                    if isinstance(metric_data, dict):
                        for key in [
                            "reasoning_score",
                            "avg_documents_used",
                            "multi_hop_rate",
                            "avg_chain_length",
                            "integration_score",
                            "factuality_score",
                        ]:
                            if key in metric_data:
                                multi_hop_scores[f"{metric_name}_{key}"] = metric_data[key]
                all_metrics.update(multi_hop_scores)
                logger.info(f"Multi-hop metrics calculated: {list(multi_hop_scores.keys())}")
            except Exception as e:
                logger.error(f"Error calculating multi-hop metrics: {e}", exc_info=True)

        # Store metrics
        self.tracker.add_metrics(all_metrics)
        self._record_metric_coverage(metric_coverage)

        # Finish experiment
        experiment = self.tracker.finish_experiment()
        logger.info(f"Evaluation complete: {experiment_id}")

        # Add results_path if available
        if "results_path" not in experiment:
            # Try to get from tracker
            if hasattr(self.tracker, "results_dir"):
                results_file = (
                    self.tracker.results_dir / f"{experiment_name}_{experiment_id[:8]}.json"
                )
                if results_file.exists():
                    experiment["results_path"] = str(results_file)

        experiment["query_summary"] = query_summary
        experiment["metric_coverage"] = metric_coverage

        # Add health monitoring info to result
        if health_report:
            experiment["health_report"] = health_report.to_dict()
            experiment["early_exit"] = early_exit
            if early_exit:
                experiment["abort_reason"] = "health_check_failed"

            # Log health report to LangSmith if using that tracker
            if isinstance(self.tracker, LangSmithExperimentTracker):
                self.tracker.log_health_report(health_report.to_dict())

        return experiment

    async def async_run_evaluation(
        self,
        dataset: BaseDatasetLoader,
        experiment_name: str,
        max_examples: int | None = None,
        random_seed: int | None = None,
        randomize: bool = True,
        config: dict[str, Any] | None = None,
        progress_callback: Callable | None = None,
        enable_early_exit: bool = True,
        verbose_progress: bool = False,
        max_concurrent_queries: int = 8,
    ) -> dict[str, Any]:
        """Async run complete evaluation pipeline using asyncio.

        This method provides better throughput for I/O-bound workloads,
        especially when using cloud LLM APIs with high latency.

        Args:
            dataset: Dataset loader to evaluate on.
            experiment_name: Name for this experiment.
            max_examples: Maximum number of examples to evaluate.
            random_seed: Optional random seed for reproducible example selection.
                If None and randomize=True, uses system time for seed.
            randomize: Whether to randomize example order before selecting max_examples.
                Defaults to True to avoid local minima.
            config: Optional experiment configuration.
            progress_callback: Optional callback function for progress updates.
                Called with (current, total, message) arguments.
                If None and verbose_progress is True, uses default progress bar.
            enable_early_exit: Whether to enable early exit on critical health issues.
            verbose_progress: Whether to print progress to stdout if no callback provided.
            max_concurrent_queries: Maximum number of queries to process concurrently.
                Defaults to 8 for async execution.

        Returns:
            Dictionary with complete experiment results and metrics.

        Raises:
            EvaluationAbortedError: If evaluation is aborted due to critical health issues.
        """
        logger.info(f"Starting async evaluation: {experiment_name}")

        # Use default progress callback if verbose mode and no callback provided
        if progress_callback is None and verbose_progress:
            progress_callback = default_progress_callback

        # Reset health monitor for new evaluation
        if self.health_monitor:
            self.health_monitor.reset()

        # Load dataset
        examples = dataset.get_examples()

        # Randomize if enabled
        if randomize:
            import random

            rng = random.Random(random_seed)  # None uses system time
            examples = examples.copy()
            rng.shuffle(examples)
            logger.info(f"Randomized {len(examples)} examples (seed: {random_seed})")

        if max_examples:
            examples = examples[:max_examples]
        logger.info(f"Loaded {len(examples)} examples from dataset")

        # Start experiment tracking
        exp_config = config or {}
        exp_config.update(
            {
                "dataset": dataset.__class__.__name__,
                "num_examples": len(examples),
                "enable_ragas": self.enable_ragas,
                "judge": getattr(self, "judge_info", None),
                "context_fallback": self.context_fallback,
                "enable_workflow": self.enable_workflow,
                "enable_multi_hop": self.enable_multi_hop,
                "async": True,
                "max_concurrent_queries": max_concurrent_queries,
            }
        )
        # Store randomization info for reproducibility
        if randomize:
            exp_config["random_seed"] = random_seed
            exp_config["randomized"] = True
        else:
            exp_config["randomized"] = False

        # Store eval LLM info if used
        if self.eval_llm_provider and self.eval_llm_model:
            exp_config["eval_llm_provider"] = self.eval_llm_provider
            exp_config["eval_llm_model"] = self.eval_llm_model

        experiment_id = self.tracker.start_experiment(experiment_name, exp_config)

        # Collect data for metrics
        questions = []
        answers = []
        contexts_list = []
        ground_truths = []
        workflow_traces = []
        multi_hop_traces = []
        processed = 0
        failed_count = 0
        skipped_count = 0
        fallback_count = 0
        no_retrieval_count = 0

        # Use recursion limit from config or default
        agent_config = {"recursion_limit": config.get("recursion_limit", 50) if config else 50}

        # Execute queries with async concurrency control
        logger.info(
            f"Executing {len(examples)} queries asynchronously "
            f"(max_concurrent={max_concurrent_queries})..."
        )
        early_exit = False
        health_report = None

        # Use semaphore to limit concurrency
        semaphore = asyncio.Semaphore(max_concurrent_queries)

        async def evaluate_with_semaphore(example: Any, index: int) -> dict[str, Any]:
            """Evaluate query with semaphore for concurrency control."""
            async with semaphore:
                return await self._evaluate_single_query_async(example, index, agent_config)

        # Create tasks for all queries
        tasks = [evaluate_with_semaphore(example, i) for i, example in enumerate(examples)]

        # Execute all queries concurrently
        completed = 0
        results_by_index: dict[int, dict[str, Any]] = {}

        # Process results as they complete
        for coro in asyncio.as_completed(tasks):
            try:
                result_data = await coro
                index = result_data["index"]
                results_by_index[index] = result_data
                completed += 1

                # Build progress message
                if self.health_monitor:
                    status_line = self.health_monitor.format_status_line()
                    progress_msg = f"Completed {completed}/{len(examples)} queries | {status_line}"
                else:
                    progress_msg = f"Completed {completed}/{len(examples)} queries"

                if progress_callback:
                    progress_callback(completed, len(examples), progress_msg)

                # Check health periodically (every 5 queries)
                if self.health_monitor and enable_early_exit and completed % 5 == 0:
                    try:
                        self.health_monitor.check_and_raise_if_critical()
                    except EvaluationAbortedError as abort_error:
                        logger.error(f"Evaluation aborted: {abort_error.message}")
                        early_exit = True
                        health_report = abort_error.health_report
                        # Cancel remaining tasks
                        for task in tasks:
                            if not task.done():
                                task.cancel()
                        break
            except Exception as e:
                logger.error(f"Error in async query evaluation: {e}", exc_info=True)

        # Process results in order (same as sync version)
        for i in range(len(examples)):
            if i not in results_by_index:
                # Skip if query was cancelled or not completed
                continue

            result_data = results_by_index[i]
            processed += 1

            # Failed/skipped queries carry a placeholder answer ("[ERROR: ...]"). They must not be
            # scored as if they were real answers, so they are kept out of the metric inputs.
            scoreable = True
            if result_data.get("error"):
                failed_count += 1
                scoreable = False
            elif result_data.get("skipped"):
                skipped_count += 1
                scoreable = False

            if scoreable and result_data.get("contexts_fallback"):
                fallback_count += 1

            if scoreable and result_data.get("no_retrieval"):
                # context_fallback="exclude": answered without retrieval, so not RAGAS-scored
                no_retrieval_count += 1
            elif scoreable:
                questions.append(result_data["question"])
                answers.append(result_data["answer"])
                contexts_list.append(result_data["contexts"])
                ground_truths.append(result_data["ground_truth"])

            if scoreable:
                # Traces feed the workflow metrics, which are valid for answers given without
                # retrieval
                if result_data["workflow_trace"]:
                    workflow_traces.append(result_data["workflow_trace"])
                if result_data["multi_hop_trace"]:
                    multi_hop_traces.append(result_data["multi_hop_trace"])

            # Add to tracker (all queries are recorded, including failed ones)
            metadata = {"example_index": i}
            if scoreable and result_data.get("no_retrieval"):
                metadata["excluded_from_ragas"] = "no_retrieval"
            if not scoreable:
                metadata["excluded_from_metrics"] = (
                    "error" if result_data.get("error") else "skipped"
                )
            if result_data["workflow_trace"]:
                metadata["workflow_trace"] = result_data["workflow_trace"].to_dict()
            if result_data["multi_hop_trace"]:
                metadata["multi_hop_trace"] = result_data["multi_hop_trace"].to_dict()

            self.tracker.add_result(
                question=result_data["question"],
                answer=result_data["answer"],
                contexts=result_data["contexts"],
                ground_truth=result_data["ground_truth"],
                metadata=metadata,
            )

        # Get final health report if monitoring
        if self.health_monitor and not health_report:
            health_report = self.health_monitor.get_health_report()

        # Log query execution summary
        if self.health_monitor:
            logger.info(
                f"Query execution complete: {self.health_monitor.successful_queries} successful, "
                f"{self.health_monitor.failed_queries} failed"
            )
        else:
            logger.info(
                f"Query execution complete: {len(answers)} successful, "
                f"{failed_count + skipped_count} failed or skipped"
            )

        query_summary = {
            "total": processed,
            "scored": len(answers),
            "failed": failed_count,
            "skipped": skipped_count,
            "gold_context_fallback": fallback_count,
            "no_retrieval_excluded": no_retrieval_count,
        }
        self._record_query_summary(query_summary)

        # Calculate metrics (same as sync version)
        all_metrics = {}
        metric_coverage: dict[str, dict[str, int]] = {}

        # RAGAS metrics
        if self.ragas_metrics and self.enable_ragas and not answers:
            logger.warning("No successfully answered queries to score; skipping RAGAS metrics.")
        elif self.ragas_metrics and self.enable_ragas:
            logger.info("Calculating RAGAS metrics...")
            try:
                valid_ground_truths = None
                if ground_truths and all(gt for gt in ground_truths):
                    valid_ground_truths = ground_truths
                elif ground_truths:
                    logger.warning(
                        f"Some ground truths are empty. {sum(1 for gt in ground_truths if not gt)}/{len(ground_truths)} are empty."
                    )
                    valid_ground_truths = None

                ragas_results = self.ragas_metrics.calculate_all_metrics(
                    questions=questions,
                    answers=answers,
                    contexts=contexts_list,
                    ground_truths=valid_ground_truths,
                )
                ragas_scores = ragas_results.get("scores", {})
                coverage = ragas_results.get("coverage")
                if isinstance(coverage, dict):
                    metric_coverage.update(coverage)
                valid_ragas_scores = {k: v for k, v in ragas_scores.items() if v is not None}
                all_metrics.update(valid_ragas_scores)
                logger.info(f"RAGAS metrics calculated: {list(valid_ragas_scores.keys())}")
            except Exception as e:
                logger.error(f"Error calculating RAGAS metrics: {e}", exc_info=True)

        # Workflow metrics
        if self.workflow_metrics and self.enable_workflow and workflow_traces:
            logger.info("Calculating workflow metrics...")
            try:
                workflow_results = self.workflow_metrics.calculate_all_metrics(workflow_traces)
                workflow_scores = {}
                for metric_name, metric_data in workflow_results.items():
                    if isinstance(metric_data, dict):
                        for key in [
                            "accuracy",
                            "precision",
                            "rewriting_rate",
                            "avg_steps",
                            "avg_calls",
                        ]:
                            if key in metric_data:
                                workflow_scores[f"{metric_name}_{key}"] = metric_data[key]
                all_metrics.update(workflow_scores)
                logger.info(f"Workflow metrics calculated: {list(workflow_scores.keys())}")
            except Exception as e:
                logger.error(f"Error calculating workflow metrics: {e}", exc_info=True)

        # Multi-hop metrics
        if self.multi_hop_metrics and self.enable_multi_hop and multi_hop_traces:
            logger.info("Calculating multi-hop metrics...")
            try:
                multi_hop_results = self.multi_hop_metrics.calculate_all_metrics(multi_hop_traces)
                multi_hop_scores = {}
                for metric_name, metric_data in multi_hop_results.items():
                    if isinstance(metric_data, dict):
                        for key in [
                            "reasoning_score",
                            "avg_documents_used",
                            "multi_hop_rate",
                            "avg_chain_length",
                            "integration_score",
                            "factuality_score",
                        ]:
                            if key in metric_data:
                                multi_hop_scores[f"{metric_name}_{key}"] = metric_data[key]
                all_metrics.update(multi_hop_scores)
                logger.info(f"Multi-hop metrics calculated: {list(multi_hop_scores.keys())}")
            except Exception as e:
                logger.error(f"Error calculating multi-hop metrics: {e}", exc_info=True)

        # Store metrics
        self.tracker.add_metrics(all_metrics)
        self._record_metric_coverage(metric_coverage)

        # Finish experiment
        experiment = self.tracker.finish_experiment()
        logger.info(f"Evaluation complete: {experiment_id}")

        # Add results_path if available
        if "results_path" not in experiment:
            if hasattr(self.tracker, "results_dir"):
                results_file = (
                    self.tracker.results_dir / f"{experiment_name}_{experiment_id[:8]}.json"
                )
                if results_file.exists():
                    experiment["results_path"] = str(results_file)

        experiment["query_summary"] = query_summary
        experiment["metric_coverage"] = metric_coverage

        # Add health monitoring info to result
        if health_report:
            experiment["health_report"] = health_report.to_dict()
            experiment["early_exit"] = early_exit
            if early_exit:
                experiment["abort_reason"] = "health_check_failed"

            # Log health report to LangSmith if using that tracker
            if isinstance(self.tracker, LangSmithExperimentTracker):
                self.tracker.log_health_report(health_report.to_dict())

        return experiment

    def evaluate_multiple_datasets(
        self,
        datasets: list[BaseDatasetLoader],
        experiment_name_prefix: str = "evaluation",
        max_examples_per_dataset: int | None = None,
        config: dict[str, Any] | None = None,
        progress_callback: Callable | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate agent on multiple datasets.

        Args:
            datasets: List of dataset loaders to evaluate on.
            experiment_name_prefix: Prefix for experiment names.
            max_examples_per_dataset: Maximum examples per dataset.
            config: Optional experiment configuration.
            progress_callback: Optional progress callback.

        Returns:
            List of experiment result dictionaries.
        """
        results = []
        for i, dataset in enumerate(datasets):
            dataset_name = dataset.__class__.__name__
            experiment_name = f"{experiment_name_prefix}_{dataset_name.lower()}"
            logger.info(f"Evaluating dataset {i + 1}/{len(datasets)}: {dataset_name}")

            result = self.run_evaluation(
                dataset=dataset,
                experiment_name=experiment_name,
                max_examples=max_examples_per_dataset,
                config=config,
                progress_callback=progress_callback,
            )
            results.append(result)

        return results
