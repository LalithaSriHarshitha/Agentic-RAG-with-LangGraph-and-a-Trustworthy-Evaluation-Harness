"""Unit tests for BaselineEvaluator (fast, mocked tests)."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.agent import RAGAgent
from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader
from rag_agent.evaluation.pipelines.baseline_evaluator import BaselineEvaluator


@pytest.mark.unit
class TestBaselineEvaluatorInitialization:
    """Tests for BaselineEvaluator initialization."""

    @patch("rag_agent.evaluation.pipelines.baseline_evaluator.RAGASMetrics")
    def test_initialization_with_ragas(self, mock_ragas_metrics_class):
        """Test initialization with RAGAS enabled."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_ragas_metrics = MagicMock()
        mock_ragas_metrics_class.return_value = mock_ragas_metrics

        evaluator = BaselineEvaluator(agent=mock_agent)

        assert evaluator.agent == mock_agent
        assert evaluator.ragas_metrics is not None
        mock_ragas_metrics_class.assert_called_once()

    @patch("rag_agent.evaluation.pipelines.baseline_evaluator.RAGASMetrics")
    def test_initialization_with_custom_tracker(self, mock_ragas_metrics_class):
        """Test initialization with custom tracker."""
        from rag_agent.evaluation.tracking.experiment_tracker import ExperimentTracker

        mock_agent = MagicMock(spec=RAGAgent)
        custom_tracker = ExperimentTracker()

        evaluator = BaselineEvaluator(agent=mock_agent, tracker=custom_tracker)

        assert evaluator.tracker == custom_tracker


@pytest.mark.unit
class TestBaselineEvaluatorEvaluateDataset:
    """Tests for evaluate_dataset method."""

    def test_evaluate_dataset_with_mocked_agent(self):
        """Test evaluate_dataset with mocked agent."""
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

        evaluator = BaselineEvaluator(agent=mock_agent)
        dataset = SyntheticDatasetLoader()

        result = evaluator.evaluate_dataset(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        assert mock_agent.invoke.called
        assert "metrics" in result
        assert "experiment_id" in result or "experiment" in result

    def test_workflow_trace_extraction(self):
        """Test workflow trace extraction."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        evaluator = BaselineEvaluator(agent=mock_agent)
        dataset = SyntheticDatasetLoader()

        result = evaluator.evaluate_dataset(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        # Workflow tracer should extract traces
        assert evaluator.tracer is not None
        assert "metrics" in result

    def test_multi_hop_metrics_when_enabled(self):
        """Test multi-hop metrics when enabled."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ],
            "__execution_trace__": None,
        }
        mock_agent.invoke.return_value = mock_result

        evaluator = BaselineEvaluator(agent=mock_agent)
        dataset = SyntheticDatasetLoader()

        result = evaluator.evaluate_dataset(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
            enable_multi_hop=True,
        )

        assert evaluator.multi_hop_metrics is not None
        assert "metrics" in result

    @patch("rag_agent.evaluation.pipelines.baseline_evaluator.RAGASMetrics")
    def test_ragas_metric_calculation(self, mock_ragas_metrics_class):
        """Test RAGAS metric calculation."""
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

        evaluator = BaselineEvaluator(agent=mock_agent)
        dataset = SyntheticDatasetLoader()

        result = evaluator.evaluate_dataset(
            dataset=dataset,
            experiment_name="test",
            max_examples=1,
        )

        mock_ragas_metrics.calculate_all_metrics.assert_called_once()
        assert "metrics" in result


@pytest.mark.unit
class TestBaselineEvaluatorEvaluateCustom:
    """Tests for evaluate_custom method."""

    def test_evaluate_custom_with_questions(self):
        """Test evaluate_custom with questions."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_agent.query.return_value = "Answer"

        evaluator = BaselineEvaluator(agent=mock_agent)

        questions = ["What is RAG?", "What is LangChain?"]
        result = evaluator.evaluate_custom(
            questions=questions,
            experiment_name="custom_test",
        )

        assert mock_agent.query.call_count == 2
        assert "metrics" in result
        assert "experiment_id" in result or "experiment" in result

    @patch("rag_agent.evaluation.pipelines.baseline_evaluator.RAGASMetrics")
    def test_evaluate_custom_with_ground_truths(self, mock_ragas_metrics_class):
        """Test evaluate_custom with ground truths."""
        mock_ragas_metrics = MagicMock()
        mock_ragas_metrics.calculate_all_metrics.return_value = {"scores": {"faithfulness": 0.95}}
        mock_ragas_metrics_class.return_value = mock_ragas_metrics

        mock_agent = MagicMock(spec=RAGAgent)
        mock_agent.query.return_value = "Answer"

        evaluator = BaselineEvaluator(agent=mock_agent)

        questions = ["What is RAG?"]
        ground_truths = ["RAG is Retrieval-Augmented Generation"]
        contexts = [["Source 1", "Source 2"]]

        result = evaluator.evaluate_custom(
            questions=questions,
            ground_truths=ground_truths,
            contexts=contexts,
            experiment_name="custom_test",
        )

        mock_ragas_metrics.calculate_all_metrics.assert_called_once()
        assert "metrics" in result

    def test_evaluate_custom_without_ground_truths(self):
        """Test evaluate_custom without ground truths (no RAGAS)."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_agent.query.return_value = "Answer"

        evaluator = BaselineEvaluator(agent=mock_agent)

        questions = ["What is RAG?"]
        result = evaluator.evaluate_custom(
            questions=questions,
            experiment_name="custom_test",
        )

        assert "metrics" in result
        # Without ground truths, RAGAS metrics should not be calculated
        # (or should be empty)
