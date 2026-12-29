"""Minimal baseline evaluation pipeline."""

import logging
from typing import Any

from langchain_core.messages import ToolMessage

from ...agent import RAGAgent
from ..datasets.base_loader import BaseDatasetLoader
from ..metrics.multi_hop_metrics import MultiHopMetrics
from ..metrics.ragas_metrics import RAGASMetrics
from ..metrics.workflow_metrics import WorkflowMetrics
from ..tracing.multi_hop_tracer import MultiHopTracer
from ..tracing.workflow_tracer import WorkflowTracer
from ..tracking.experiment_tracker import ExperimentTracker

logger = logging.getLogger(__name__)


class BaselineEvaluator:
    """Minimal baseline evaluator for RAG agent."""

    def __init__(
        self,
        agent: RAGAgent,
        tracker: ExperimentTracker | None = None,
    ):
        """Initialize baseline evaluator.

        Args:
            agent: The RAG agent to evaluate.
            tracker: Optional experiment tracker. If None, creates a default one.
        """
        self.agent = agent
        self.tracker = tracker or ExperimentTracker()
        # Create RAGAS metrics with wrapped embeddings for compatibility
        # We'll create embeddings from the agent if available, or use RAGAS defaults
        embeddings_for_ragas = None
        try:
            # Try to get embeddings from agent's retriever if available
            if hasattr(agent, "retriever") and hasattr(agent.retriever, "vectorstore"):
                vectorstore = agent.retriever.vectorstore
                if hasattr(vectorstore, "embeddings"):
                    # Wrap LangChain embeddings for RAGAS compatibility
                    from langchain_openai import OpenAIEmbeddings
                    from ragas.embeddings import LangchainEmbeddingsWrapper

                    if isinstance(vectorstore.embeddings, OpenAIEmbeddings):
                        embeddings_for_ragas = LangchainEmbeddingsWrapper(vectorstore.embeddings)
        except Exception as e:
            # If we can't get embeddings, RAGAS will use defaults
            logger.warning(
                "Could not extract embeddings for RAGAS (%s); RAGAS will use its default "
                "embeddings, so answer_relevancy may not be comparable with other runs.",
                e,
            )
        self.ragas_metrics = RAGASMetrics(embeddings=embeddings_for_ragas)
        self.workflow_metrics = WorkflowMetrics()
        self.multi_hop_metrics = MultiHopMetrics()
        self.tracer = WorkflowTracer()
        self.multi_hop_tracer = MultiHopTracer()

    def evaluate_dataset(
        self,
        dataset: BaseDatasetLoader,
        experiment_name: str = "baseline",
        max_examples: int | None = None,
        config: dict[str, Any] | None = None,
        enable_multi_hop: bool = False,
    ) -> dict[str, Any]:
        """Evaluate agent on a dataset.

        Args:
            dataset: Dataset loader to evaluate on.
            experiment_name: Name for this experiment.
            max_examples: Maximum number of examples to evaluate. If None, evaluates all.
            config: Optional experiment configuration.

        Returns:
            Dictionary with experiment results and metrics.
        """
        # Load dataset
        examples = dataset.get_examples()
        if max_examples:
            examples = examples[:max_examples]

        # Start experiment
        exp_config = config or {}
        exp_config.update(
            {
                "dataset": dataset.__class__.__name__,
                "num_examples": len(examples),
                "agent_type": "baseline",
            }
        )
        self.tracker.start_experiment(experiment_name, exp_config)

        # Run queries
        questions = []
        answers = []
        contexts_list = []
        ground_truths = []
        workflow_traces = []  # Store traces for workflow metrics

        gold_context_fallback = 0
        print(f"Running {len(examples)} queries...")
        for i, example in enumerate(examples):
            print(f"  Query {i + 1}/{len(examples)}: {example.question[:50]}...")

            # Query agent and get full execution trace
            from langchain_core.messages import HumanMessage

            result = self.agent.invoke([HumanMessage(content=example.question)])
            answer = result["messages"][-1].content

            # Extract retrieved contexts from tool messages
            contexts = []
            for msg in result["messages"]:
                # Check if it's a ToolMessage (retrieved content)
                if isinstance(msg, ToolMessage):
                    if msg.content:
                        # Split by double newline to get individual documents
                        doc_texts = msg.content.split("\n\n")
                        contexts.extend(doc_texts)
                # Also check for tool call results in message content
                elif hasattr(msg, "name") and msg.name == "retrieve":
                    if hasattr(msg, "content") and msg.content:
                        doc_texts = msg.content.split("\n\n")
                        contexts.extend(doc_texts)

            # If no contexts found in execution, use example contexts as fallback
            if not contexts:
                contexts = example.contexts if example.contexts else []
                gold_context_fallback += bool(contexts)

            # Store results
            questions.append(example.question)
            answers.append(answer)
            contexts_list.append(contexts)
            ground_truths.append(example.answer)

            # Extract workflow trace
            trace = self.tracer.extract_trace_from_messages(
                question=example.question,
                answer=answer,
                messages=result["messages"],
                metadata={"example_index": i},
            )

            # Store trace for later metric calculation
            workflow_traces.append(trace)

            # Add to tracker
            self.tracker.add_result(
                question=example.question,
                answer=answer,
                contexts=contexts,
                ground_truth=example.answer,
                metadata={
                    "example_index": i,
                    "workflow_trace": {
                        "retrieval_decision": trace.retrieval_decision,
                        "retrieval_calls": trace.retrieval_calls,
                        "query_rewrites": trace.query_rewrites,
                        "graph_steps": trace.graph_steps,
                        "nodes_visited": trace.nodes_visited,
                    },
                },
            )

        # Calculate workflow metrics from collected traces
        workflow_metrics_result = self.workflow_metrics.calculate_all_metrics(workflow_traces)

        # Calculate multi-hop metrics if enabled (for multi-hop datasets)
        multi_hop_metrics_result = {}
        if enable_multi_hop:
            # Extract multi-hop traces
            multi_hop_traces = []
            for i, example in enumerate(examples):
                trace = self.multi_hop_tracer.extract_trace_from_messages(
                    question=example.question,
                    answer=answers[i],
                    messages=[],  # We don't store full messages, use contexts
                    contexts=contexts_list[i],
                    metadata={"example_index": i},
                )
                multi_hop_traces.append(trace)

            multi_hop_metrics_result = self.multi_hop_metrics.calculate_all_metrics(
                multi_hop_traces
            )

        if gold_context_fallback:
            logger.warning(
                "%d of %d queries retrieved no contexts and were graded against the dataset's "
                "gold contexts instead; context-based metrics are optimistic for those queries.",
                gold_context_fallback,
                len(examples),
            )

        # Calculate metrics
        metrics = {}
        ragas_error: str | None = None
        ragas_scored: int | None = None
        if self.ragas_metrics:
            print("Calculating RAGAS metrics...")
            try:
                # Filter out empty contexts for RAGAS
                valid_indices = [i for i, ctx in enumerate(contexts_list) if ctx]
                ragas_scored = len(valid_indices)
                if ragas_scored < len(contexts_list):
                    logger.warning(
                        "%d of %d examples had no retrieved contexts and are excluded from RAGAS.",
                        len(contexts_list) - ragas_scored,
                        len(contexts_list),
                    )
                if not valid_indices:
                    print("Warning: No valid contexts found for RAGAS metrics")
                else:
                    filtered_questions = [questions[i] for i in valid_indices]
                    filtered_answers = [answers[i] for i in valid_indices]
                    filtered_contexts = [contexts_list[i] for i in valid_indices]
                    filtered_ground_truths = (
                        [ground_truths[i] for i in valid_indices]
                        if ground_truths and all(gt for gt in ground_truths)
                        else None
                    )

                    ragas_results = self.ragas_metrics.calculate_all_metrics(
                        questions=filtered_questions,
                        answers=filtered_answers,
                        contexts=filtered_contexts,
                        ground_truths=filtered_ground_truths,
                    )
                metrics = ragas_results.get("scores", {})
                self.tracker.add_metrics(metrics)
                print(f"RAGAS metrics calculated: {list(metrics.keys())}")
            except Exception as e:
                logger.exception("Could not calculate RAGAS metrics")
                print(f"Warning: Could not calculate RAGAS metrics: {e}")
                ragas_error = str(e)

        # Add workflow metrics
        workflow_metrics_scores = {}
        for metric_name, metric_data in workflow_metrics_result.items():
            # Extract key scores from workflow metrics
            if isinstance(metric_data, dict):
                # Extract the main score (accuracy, precision, rate, etc.)
                for key in ["accuracy", "precision", "rewriting_rate", "avg_steps", "avg_calls"]:
                    if key in metric_data:
                        workflow_metrics_scores[f"{metric_name}_{key}"] = metric_data[key]
        self.tracker.add_metrics(workflow_metrics_scores)
        metrics.update(workflow_metrics_scores)

        # Add multi-hop metrics if calculated
        if multi_hop_metrics_result:
            multi_hop_metrics_scores = {}
            for metric_name, metric_data in multi_hop_metrics_result.items():
                if isinstance(metric_data, dict):
                    # Extract key scores from multi-hop metrics
                    for key in [
                        "reasoning_score",
                        "avg_documents_used",
                        "multi_hop_rate",
                        "avg_chain_length",
                        "integration_score",
                        "factuality_score",
                    ]:
                        if key in metric_data:
                            multi_hop_metrics_scores[f"{metric_name}_{key}"] = metric_data[key]
            self.tracker.add_metrics(multi_hop_metrics_scores)
            metrics.update(multi_hop_metrics_scores)

        # Finish experiment
        experiment = self.tracker.finish_experiment()

        return {
            "experiment": experiment,
            "metrics": metrics,
            "num_queries": len(examples),
            "ragas_error": ragas_error,
            "ragas_examples_scored": ragas_scored,
            "gold_context_fallback": gold_context_fallback,
        }

    def evaluate_custom(
        self,
        questions: list[str],
        ground_truths: list[str] | None = None,
        contexts: list[list[str]] | None = None,
        experiment_name: str = "custom_baseline",
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate agent on custom questions.

        Args:
            questions: List of questions to evaluate.
            ground_truths: Optional list of ground truth answers.
            contexts: Optional list of context lists (for metrics).
            experiment_name: Name for this experiment.
            config: Optional experiment configuration.

        Returns:
            Dictionary with experiment results and metrics.
        """
        # Start experiment
        exp_config = config or {}
        exp_config.update(
            {
                "num_examples": len(questions),
                "agent_type": "baseline",
            }
        )
        self.tracker.start_experiment(experiment_name, exp_config)

        # Run queries
        answers = []
        contexts_list = contexts or [[]] * len(questions)

        print(f"Running {len(questions)} queries...")
        for i, question in enumerate(questions):
            print(f"  Query {i + 1}/{len(questions)}: {question[:50]}...")

            # Query agent
            answer = self.agent.query(question)
            answers.append(answer)

            # Add to tracker
            self.tracker.add_result(
                question=question,
                answer=answer,
                contexts=contexts_list[i],
                ground_truth=ground_truths[i] if ground_truths else None,
                metadata={"question_index": i},
            )

        # Calculate metrics
        metrics = {}
        ragas_error: str | None = None
        if self.ragas_metrics and ground_truths:
            print("Calculating RAGAS metrics...")
            try:
                ragas_results = self.ragas_metrics.calculate_all_metrics(
                    questions=questions,
                    answers=answers,
                    contexts=contexts_list,
                    ground_truths=ground_truths,
                )
                metrics = ragas_results.get("scores", {})
                self.tracker.add_metrics(metrics)
            except Exception as e:
                logger.exception("Could not calculate RAGAS metrics")
                print(f"Warning: Could not calculate RAGAS metrics: {e}")
                ragas_error = str(e)

        # Finish experiment
        experiment = self.tracker.finish_experiment()

        return {
            "experiment": experiment,
            "metrics": metrics,
            "num_queries": len(questions),
            "ragas_error": ragas_error,
        }
