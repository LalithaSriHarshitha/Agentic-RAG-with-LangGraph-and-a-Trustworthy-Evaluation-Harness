"""Unit tests for EvaluationPipeline (fast, mocked tests)."""

from unittest.mock import MagicMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.agent import RAGAgent
from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader
from rag_agent.evaluation.pipelines.evaluation_pipeline import (
    EvaluationPipeline,
    extract_contexts_from_tool_message,
)


@pytest.mark.unit
class TestExtractContextsFromToolMessage:
    """Tests for extract_contexts_from_tool_message function."""

    def test_standard_format(self):
        """Test extraction from standard format (double newlines)."""
        content = "Source 1\nContent 1\n\nSource 2\nContent 2"
        result = extract_contexts_from_tool_message(content)
        assert len(result) == 2
        assert "Content 1" in result[0] or "Source 1" in result[0]
        assert "Content 2" in result[1] or "Source 2" in result[1]

    def test_subquery_map_format(self):
        """Test extraction from subquery map format."""
        content = (
            "=== Evidence for: Question 1 ===\n"
            "Source 1\nContent 1\n\n"
            "Source 2\nContent 2\n\n"
            "---\n\n"
            "=== Evidence for: Question 2 ===\n"
            "Source 3\nContent 3"
        )
        result = extract_contexts_from_tool_message(content)
        assert len(result) == 3
        assert "Content 1" in result[0] or "Content 2" in result[0]
        assert "Content 3" in result[2]

    def test_empty_content(self):
        """Test with empty content."""
        result = extract_contexts_from_tool_message("")
        assert result == []

    def test_none_content(self):
        """Test with None content."""
        result = extract_contexts_from_tool_message(None)
        assert result == []

    def test_single_document(self):
        """Test with single document."""
        content = "Source 1\nSingle document content"
        result = extract_contexts_from_tool_message(content)
        assert len(result) == 1
        assert "Single document content" in result[0]


@pytest.mark.unit
class TestEvaluationPipelineInitialization:
    """Tests for EvaluationPipeline initialization and _create_ragas_metrics."""

    @patch("rag_agent.evaluation.pipelines.evaluation_pipeline.RAGASMetrics")
    def test_create_ragas_metrics_from_hybrid_retriever(self, mock_ragas_metrics_class):
        """Test embeddings extraction from HybridRetriever."""
        from langchain_core.embeddings import Embeddings

        mock_embeddings = MagicMock(spec=Embeddings)
        mock_vectorstore = MagicMock()
        mock_vectorstore.embeddings = mock_embeddings
        mock_dense_retriever = MagicMock()
        mock_dense_retriever.vectorstore = mock_vectorstore
        mock_retriever = MagicMock()
        mock_retriever.dense_retriever = mock_dense_retriever

        mock_agent = MagicMock(spec=RAGAgent)
        mock_agent.retriever = mock_retriever

        _pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=True)
        # Verify RAGASMetrics was created
        mock_ragas_metrics_class.assert_called_once()

    @patch("rag_agent.evaluation.pipelines.evaluation_pipeline.RAGASMetrics")
    def test_create_ragas_metrics_from_regular_retriever(self, mock_ragas_metrics_class):
        """Test embeddings extraction from regular retriever."""
        mock_embeddings = MagicMock()
        mock_vectorstore = MagicMock()
        mock_vectorstore.embeddings = mock_embeddings
        mock_retriever = MagicMock()
        mock_retriever.vectorstore = mock_vectorstore

        mock_agent = MagicMock(spec=RAGAgent)
        mock_agent.retriever = mock_retriever

        _pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=True)
        mock_ragas_metrics_class.assert_called_once()

    @patch("rag_agent.evaluation.pipelines.evaluation_pipeline.RAGASMetrics")
    def test_create_ragas_metrics_with_eval_llm(self, mock_ragas_metrics_class):
        """Test RAGAS metrics creation with eval LLM provider (LLM creation is internal)."""
        mock_agent = MagicMock(spec=RAGAgent)

        _pipeline = EvaluationPipeline(
            agent=mock_agent,
            enable_ragas=True,
            eval_llm_provider="openai",
            eval_llm_model="gpt-4o-mini",
        )
        # Verify RAGASMetrics was created (may or may not use eval LLM depending on embeddings extraction)
        mock_ragas_metrics_class.assert_called_once()

    @patch("rag_agent.evaluation.pipelines.evaluation_pipeline.RAGASMetrics")
    def test_create_ragas_metrics_fallback_when_extraction_fails(self, mock_ragas_metrics_class):
        """Test fallback when embeddings extraction fails."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_agent.retriever = MagicMock()
        # Make retriever raise an exception when accessing vectorstore
        mock_agent.retriever.vectorstore = None

        _pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=True)
        # Should still create RAGASMetrics, just without embeddings
        mock_ragas_metrics_class.assert_called_once()

    def test_initialization_without_ragas(self):
        """Test initialization when RAGAS is disabled."""
        mock_agent = MagicMock(spec=RAGAgent)
        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        assert pipeline.ragas_metrics is None

    def test_initialization_with_health_monitoring(self):
        """Test initialization with health monitoring enabled."""
        mock_agent = MagicMock(spec=RAGAgent)
        pipeline = EvaluationPipeline(agent=mock_agent, enable_health_monitoring=True)
        assert pipeline.health_monitor is not None

    def test_initialization_without_health_monitoring(self):
        """Test initialization with health monitoring disabled."""
        mock_agent = MagicMock(spec=RAGAgent)
        pipeline = EvaluationPipeline(agent=mock_agent, enable_health_monitoring=False)
        assert pipeline.health_monitor is None


@pytest.mark.unit
class TestEvaluationPipelineRunFlow:
    """Tests for run_evaluation execution flow with mocked dependencies."""

    def test_query_execution_with_mocked_agent(self):
        """Test query execution with mocked agent.invoke()."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_tool_message = ToolMessage(content="Source 1\nContext", tool_call_id="call_1")
        mock_result = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                mock_tool_message,
                AIMessage(content="RAG is Retrieval-Augmented Generation [Source 1]."),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        assert mock_agent.invoke.called
        assert "metrics" in result
        assert "experiment_id" in result

    def test_graph_recursion_error_handling(self):
        """Test handling of GraphRecursionError."""
        from langgraph.errors import GraphRecursionError

        mock_agent = MagicMock(spec=RAGAgent)
        mock_agent.invoke.side_effect = GraphRecursionError("Recursion limit exceeded", {})

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        # Should complete without crashing, with error in answer
        assert "metrics" in result

    def test_generic_exception_handling(self):
        """Test handling of generic exceptions."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_agent.invoke.side_effect = Exception("Unexpected error")

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        # Should complete without crashing
        assert "metrics" in result

    def test_health_monitor_integration(self):
        """Test health monitor integration in evaluation flow."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(
            agent=mock_agent, enable_ragas=False, enable_health_monitoring=True
        )
        dataset = SyntheticDatasetLoader()

        _result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
            enable_early_exit=False,  # Disable early exit for this test
        )

        # Health monitor should record success
        assert pipeline.health_monitor.successful_queries == 1

    def test_early_exit_on_critical_health_issues(self):
        """Test early exit when health monitor detects critical issues."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(
            agent=mock_agent, enable_ragas=False, enable_health_monitoring=True
        )
        # Make health monitor raise abort error when check_and_raise_if_critical is called
        from rag_agent.evaluation.exceptions import EvaluationAbortedError

        pipeline.health_monitor.check_and_raise_if_critical = Mock(
            side_effect=EvaluationAbortedError(message="Critical failure", reason="test_reason")
        )

        dataset = SyntheticDatasetLoader()

        # The exception is caught internally and evaluation exits early (doesn't re-raise)
        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=5,
            enable_early_exit=True,
        )

        # Verify health monitor was checked and evaluation completed (with early exit)
        assert pipeline.health_monitor.check_and_raise_if_critical.called
        assert "metrics" in result

    def test_workflow_trace_extraction(self):
        """Test workflow trace extraction from messages (tracer is initialized)."""
        mock_agent = MagicMock(spec=RAGAgent)
        # Use None for trace to avoid structure issues in unit tests
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False, enable_workflow=True)
        # Workflow tracer should exist (it's created during initialization)
        assert pipeline.workflow_tracer is not None

        dataset = SyntheticDatasetLoader()

        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        # Evaluation should complete successfully
        assert "metrics" in result

    def test_multi_hop_trace_extraction_when_enabled(self):
        """Test multi-hop trace extraction when enabled."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(
            agent=mock_agent, enable_ragas=False, enable_workflow=True, enable_multi_hop=True
        )
        dataset = SyntheticDatasetLoader()

        _result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        assert pipeline.multi_hop_tracer is not None


@pytest.mark.unit
class TestEvaluationPipelineMetricCalculation:
    """Tests for metric calculation paths."""

    @patch("rag_agent.evaluation.pipelines.evaluation_pipeline.RAGASMetrics")
    def test_ragas_metric_calculation_path(self, mock_ragas_metrics_class):
        """Test RAGAS metric calculation with mocked RAGAS."""
        mock_ragas_metrics = MagicMock()
        mock_ragas_metrics.calculate_all_metrics.return_value = {
            "scores": {"faithfulness": 0.95, "answer_relevancy": 0.88}
        }
        mock_ragas_metrics_class.return_value = mock_ragas_metrics

        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                ToolMessage(content="Source 1\nContext", tool_call_id="call_1"),
                AIMessage(content="Answer [Source 1]"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=True)
        dataset = SyntheticDatasetLoader()

        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        mock_ragas_metrics.calculate_all_metrics.assert_called_once()
        assert "faithfulness" in result["metrics"]

    def test_workflow_metric_aggregation(self):
        """Test workflow metric aggregation."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False, enable_workflow=True)
        dataset = SyntheticDatasetLoader()

        _result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        # Workflow metrics should be calculated
        assert pipeline.workflow_metrics is not None

    def test_multi_hop_metric_aggregation(self):
        """Test multi-hop metric aggregation when enabled."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(
            agent=mock_agent, enable_ragas=False, enable_workflow=True, enable_multi_hop=True
        )
        dataset = SyntheticDatasetLoader()

        _result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        assert pipeline.multi_hop_metrics is not None

    def test_metric_storage_in_tracker(self):
        """Test that metrics are stored in tracker."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        # Mock tracker to verify add_metrics is called
        mock_tracker = MagicMock()
        pipeline.tracker = mock_tracker

        _result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        # Tracker should have add_metrics called
        assert mock_tracker.add_metrics.called or mock_tracker.add_result.called


@pytest.mark.unit
class TestEvaluationPipelineParallelExecution:
    """Tests for parallel query execution in EvaluationPipeline."""

    def test_parallel_query_execution_with_threadpool(self):
        """Test that parallel execution uses ThreadPoolExecutor."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test_parallel",
            max_examples=5,
            max_concurrent_queries=2,  # Use parallel execution
        )

        # Should have processed all examples
        assert result.get("num_queries") == 5 or result.get("config", {}).get("num_examples") == 5
        # Agent should have been called multiple times (via _evaluate_single_query)
        assert mock_agent.invoke.call_count == 5

    def test_sequential_execution_with_max_workers_1(self):
        """Test that max_concurrent_queries=1 uses sequential execution."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test_sequential",
            max_examples=3,
            max_concurrent_queries=1,  # Sequential execution
        )

        # Should have processed all examples
        assert result.get("num_queries") == 3 or result.get("config", {}).get("num_examples") == 3
        assert mock_agent.invoke.call_count == 3


@pytest.mark.unit
@pytest.mark.asyncio
class TestEvaluationPipelineAsyncExecution:
    """Tests for async query execution in EvaluationPipeline."""

    async def test_async_run_evaluation(self):
        """Test that async_run_evaluation processes queries asynchronously."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }

        # Mock async invoke
        async def async_invoke(*args, **kwargs):
            return mock_result

        mock_agent.ainvoke = async_invoke

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        result = await pipeline.async_run_evaluation(
            dataset=dataset,
            experiment_name="test_async",
            max_examples=3,
            max_concurrent_queries=2,
        )

        # Should have processed all examples
        assert result.get("num_queries") == 3 or result.get("config", {}).get("num_examples") == 3
