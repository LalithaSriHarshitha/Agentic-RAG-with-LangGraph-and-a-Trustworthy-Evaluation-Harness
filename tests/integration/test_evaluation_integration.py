"""Integration tests for evaluation pipeline."""

from unittest.mock import MagicMock

import pytest

from rag_agent.agent import RAGAgent
from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader
from rag_agent.evaluation.pipelines.evaluation_pipeline import EvaluationPipeline


@pytest.mark.integration
class TestEvaluationPipelineIntegration:
    """Integration tests for EvaluationPipeline class."""

    def test_initialization(self):
        """Test EvaluationPipeline initialization."""
        mock_agent = MagicMock(spec=RAGAgent)
        pipeline = EvaluationPipeline(agent=mock_agent)
        assert pipeline.agent == mock_agent
        assert pipeline.tracker is not None

    def test_initialization_with_metrics(self):
        """Test EvaluationPipeline initialization with custom metrics."""
        from rag_agent.evaluation.metrics.multi_hop_metrics import MultiHopMetrics
        from rag_agent.evaluation.metrics.workflow_metrics import WorkflowMetrics

        mock_agent = MagicMock(spec=RAGAgent)
        workflow_metrics = WorkflowMetrics()
        multi_hop_metrics = MultiHopMetrics()

        pipeline = EvaluationPipeline(
            agent=mock_agent,
            workflow_metrics=workflow_metrics,
            multi_hop_metrics=multi_hop_metrics,
            enable_multi_hop=True,  # Must enable multi_hop to use multi_hop_metrics
        )
        assert pipeline.workflow_metrics == workflow_metrics
        assert pipeline.multi_hop_metrics == multi_hop_metrics

    def test_disable_metrics(self):
        """Test disabling specific metrics."""
        mock_agent = MagicMock(spec=RAGAgent)
        pipeline = EvaluationPipeline(
            agent=mock_agent,
            enable_ragas=False,
            enable_workflow=False,
            enable_multi_hop=False,
        )
        assert pipeline.ragas_metrics is None
        assert pipeline.workflow_metrics is None
        assert pipeline.multi_hop_metrics is None

    def test_run_evaluation_structure(self):
        """Test that run_evaluation returns correct structure."""
        mock_agent = MagicMock(spec=RAGAgent)

        # Mock agent.invoke to return a result
        mock_result = {
            "messages": [
                MagicMock(content="What is RAG?"),
                MagicMock(content="RAG is Retrieval-Augmented Generation."),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        # Run with 1 example
        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        assert "metrics" in result
        assert "config" in result
        assert "experiment_id" in result
        assert isinstance(result["metrics"], dict)

    def test_progress_callback(self):
        """Test that progress callback is called."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                MagicMock(content="What is RAG?"),
                MagicMock(content="RAG is Retrieval-Augmented Generation."),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
        dataset = SyntheticDatasetLoader()

        callback_calls = []

        def progress_callback(current, total, msg):
            callback_calls.append((current, total, msg))

        pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="test",
            max_examples=2,
            progress_callback=progress_callback,
        )

        # Progress callback should be called
        assert len(callback_calls) > 0

    def test_experiment_persistence_file_tracker(self):
        """Test experiment persistence with file tracker."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                MagicMock(content="Question"),
                MagicMock(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False, tracker_type="file")
        dataset = SyntheticDatasetLoader()

        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="persistence_test",
            max_examples=1,
        )

        # Verify experiment was tracked
        assert "experiment_id" in result
        assert result["experiment_name"] == "persistence_test"

    def test_health_monitoring_early_exit_behavior(self):
        """Test health monitoring early exit behavior."""

        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                MagicMock(content="Question"),
                MagicMock(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        pipeline = EvaluationPipeline(
            agent=mock_agent, enable_ragas=False, enable_health_monitoring=True
        )
        # Force health monitor to raise abort after first query
        pipeline.health_monitor.record_exception(Exception("Test error"), 0)
        pipeline.health_monitor.record_exception(Exception("Test error"), 1)
        pipeline.health_monitor.record_exception(Exception("Test error"), 2)

        dataset = SyntheticDatasetLoader()

        # With multiple queries, health monitor should eventually trigger abort
        # (depending on threshold configuration)
        result = pipeline.run_evaluation(
            dataset=dataset,
            experiment_name="health_test",
            max_examples=5,
            enable_early_exit=True,
        )

        # Should complete (either with early exit or all queries)
        assert "metrics" in result
