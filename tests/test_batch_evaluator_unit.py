"""Unit tests for BatchEvaluator (fast, mocked tests)."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from rag_agent.agent import RAGAgent
from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader
from rag_agent.evaluation.pipelines.batch_evaluator import BatchEvaluator


@pytest.mark.unit
class TestBatchEvaluatorAgentCreation:
    """Tests for agent creation from configuration."""

    @patch("rag_agent.evaluation.pipelines.batch_evaluator.create_rag_agent")
    def test_create_agent_from_config_with_documents(self, mock_create_agent):
        """Test create_agent_from_config with documents."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_create_agent.return_value = mock_agent

        evaluator = BatchEvaluator()
        documents = [Document(page_content="test")]
        config = {"model_name": "gpt-4o-mini", "temperature": 0, "chunk_size": 200}

        result = evaluator.create_agent_from_config(config, documents)

        assert result == mock_agent
        mock_create_agent.assert_called_once()
        call_kwargs = mock_create_agent.call_args[1]
        assert call_kwargs["documents"] == documents
        assert call_kwargs["model_name"] == "gpt-4o-mini"

    @patch("rag_agent.evaluation.pipelines.batch_evaluator.create_rag_agent")
    def test_config_merging_base_and_specific(self, mock_create_agent):
        """Test config merging (base + specific)."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_create_agent.return_value = mock_agent

        base_config = {"model_name": "gpt-4o", "temperature": 0.5}
        evaluator = BatchEvaluator(base_config=base_config)
        documents = [Document(page_content="test")]
        specific_config = {"temperature": 0.7}  # Override temperature

        evaluator.create_agent_from_config(specific_config, documents)

        call_kwargs = mock_create_agent.call_args[1]
        # Should use base config's model_name and specific config's temperature
        assert call_kwargs["model_name"] == "gpt-4o"
        assert call_kwargs["temperature"] == 0.7

    def test_error_when_no_documents_provided(self):
        """Test error when no documents provided."""
        evaluator = BatchEvaluator()
        config = {"model_name": "gpt-4o-mini"}

        with pytest.raises(ValueError, match="No documents"):
            evaluator.create_agent_from_config(config, documents=None)


@pytest.mark.unit
class TestBatchEvaluatorSingleConfiguration:
    """Tests for single configuration evaluation."""

    @patch("rag_agent.evaluation.pipelines.batch_evaluator.EvaluationPipeline")
    @patch("rag_agent.evaluation.pipelines.batch_evaluator.create_rag_agent")
    def test_evaluate_configuration_success_path(self, mock_create_agent, mock_pipeline_class):
        """Test evaluate_configuration success path with mocked pipeline."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_create_agent.return_value = mock_agent

        mock_pipeline = MagicMock()
        mock_pipeline.run_evaluation.return_value = {
            "experiment_id": "test-id",
            "metrics": {"faithfulness": 0.95},
        }
        mock_pipeline_class.return_value = mock_pipeline

        evaluator = BatchEvaluator()
        documents = [Document(page_content="test")]
        dataset = SyntheticDatasetLoader()
        config = {"model_name": "gpt-4o-mini"}

        result = evaluator.evaluate_configuration(
            config=config,
            dataset=dataset,
            experiment_name="test_exp",
            documents=documents,
            max_examples=1,
        )

        assert "experiment_id" in result
        assert "metrics" in result
        mock_pipeline.run_evaluation.assert_called_once()

    @patch("rag_agent.evaluation.pipelines.batch_evaluator.create_rag_agent")
    def test_evaluate_configuration_error_handling(self, mock_create_agent):
        """Test error handling and result structure on failure."""
        mock_create_agent.side_effect = Exception("Agent creation failed")

        evaluator = BatchEvaluator()
        documents = [Document(page_content="test")]
        dataset = SyntheticDatasetLoader()
        config = {"model_name": "gpt-4o-mini"}

        result = evaluator.evaluate_configuration(
            config=config,
            dataset=dataset,
            experiment_name="test_exp",
            documents=documents,
            max_examples=1,
        )

        assert "error" in result
        assert result["experiment_name"] == "test_exp"
        assert result["config"] == config


@pytest.mark.unit
class TestBatchEvaluatorMultipleConfigurations:
    """Tests for multiple configuration evaluation."""

    @patch("rag_agent.evaluation.pipelines.batch_evaluator.EvaluationPipeline")
    @patch("rag_agent.evaluation.pipelines.batch_evaluator.create_rag_agent")
    def test_sequential_evaluation_max_workers_1(self, mock_create_agent, mock_pipeline_class):
        """Test sequential evaluation (max_workers=1)."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_create_agent.return_value = mock_agent

        mock_pipeline = MagicMock()
        mock_pipeline.run_evaluation.return_value = {
            "experiment_id": "test-id",
            "metrics": {},
        }
        mock_pipeline_class.return_value = mock_pipeline

        evaluator = BatchEvaluator(max_workers=1)
        documents = [Document(page_content="test")]
        dataset = SyntheticDatasetLoader()
        configs = [
            {"model_name": "gpt-4o-mini", "name": "config1"},
            {"model_name": "gpt-4o", "name": "config2"},
        ]

        results = evaluator.evaluate_multiple_configurations(
            configurations=configs,
            dataset=dataset,
            experiment_name_prefix="batch",
            documents=documents,
            max_examples=1,
        )

        assert len(results) == 2
        assert mock_pipeline.run_evaluation.call_count == 2

    @patch("rag_agent.evaluation.pipelines.batch_evaluator.EvaluationPipeline")
    @patch("rag_agent.evaluation.pipelines.batch_evaluator.create_rag_agent")
    def test_rate_limiting_delay(self, mock_create_agent, mock_pipeline_class):
        """Test rate limiting delay configuration (delay is applied internally, tested in integration)."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_create_agent.return_value = mock_agent

        mock_pipeline = MagicMock()
        mock_pipeline.run_evaluation.return_value = {"experiment_id": "test-id", "metrics": {}}
        mock_pipeline_class.return_value = mock_pipeline

        # Rate limiting is applied internally, just verify configuration is accepted
        evaluator = BatchEvaluator(max_workers=1, rate_limit_delay=0.1)
        assert evaluator.rate_limit_delay == 0.1

        documents = [Document(page_content="test")]
        dataset = SyntheticDatasetLoader()
        configs = [{"model_name": "gpt-4o-mini"}, {"model_name": "gpt-4o"}]

        evaluator.evaluate_multiple_configurations(
            configurations=configs,
            dataset=dataset,
            experiment_name_prefix="batch",
            documents=documents,
            max_examples=1,
        )

        # Just verify the evaluation completed
        assert mock_pipeline.run_evaluation.call_count == 2

    @patch("rag_agent.evaluation.pipelines.batch_evaluator.ThreadPoolExecutor")
    @patch("rag_agent.evaluation.pipelines.batch_evaluator.EvaluationPipeline")
    @patch("rag_agent.evaluation.pipelines.batch_evaluator.create_rag_agent")
    def test_parallel_evaluation_path_max_workers_greater_than_1(
        self, mock_create_agent, mock_pipeline_class, mock_executor_class
    ):
        """Test parallel evaluation path (max_workers>1)."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_create_agent.return_value = mock_agent

        mock_pipeline = MagicMock()
        mock_pipeline.run_evaluation.return_value = {"experiment_id": "test-id", "metrics": {}}
        mock_pipeline_class.return_value = mock_pipeline

        # Mock executor context manager
        mock_executor = MagicMock()
        mock_future = MagicMock()
        mock_future.result.return_value = {"experiment_id": "test-id", "metrics": {}}
        mock_executor.__enter__.return_value.submit.return_value = mock_future
        mock_executor.__exit__.return_value = None
        mock_executor_class.return_value = mock_executor

        # Mock as_completed
        with patch(
            "rag_agent.evaluation.pipelines.batch_evaluator.as_completed"
        ) as mock_as_completed:
            mock_as_completed.return_value = [mock_future]

            evaluator = BatchEvaluator(max_workers=2)
            documents = [Document(page_content="test")]
            dataset = SyntheticDatasetLoader()
            configs = [{"model_name": "gpt-4o-mini"}, {"model_name": "gpt-4o"}]

            _results = evaluator.evaluate_multiple_configurations(
                configurations=configs,
                dataset=dataset,
                experiment_name_prefix="batch",
                documents=documents,
                max_examples=1,
            )

            mock_executor_class.assert_called_once_with(max_workers=2)

    @patch("rag_agent.evaluation.pipelines.batch_evaluator.EvaluationPipeline")
    @patch("rag_agent.evaluation.pipelines.batch_evaluator.create_rag_agent")
    def test_progress_callback_invocation(self, mock_create_agent, mock_pipeline_class):
        """Test progress callback invocation."""
        mock_agent = MagicMock(spec=RAGAgent)
        mock_create_agent.return_value = mock_agent

        mock_pipeline = MagicMock()
        mock_pipeline.run_evaluation.return_value = {"experiment_id": "test-id", "metrics": {}}
        mock_pipeline_class.return_value = mock_pipeline

        evaluator = BatchEvaluator(max_workers=1)
        documents = [Document(page_content="test")]
        dataset = SyntheticDatasetLoader()
        configs = [{"model_name": "gpt-4o-mini"}, {"model_name": "gpt-4o"}]

        callback_calls = []

        def progress_callback(current, total, msg):
            callback_calls.append((current, total, msg))

        evaluator.evaluate_multiple_configurations(
            configurations=configs,
            dataset=dataset,
            experiment_name_prefix="batch",
            documents=documents,
            max_examples=1,
            progress_callback=progress_callback,
        )

        assert len(callback_calls) > 0


@pytest.mark.unit
class TestBatchEvaluatorReportGeneration:
    """Tests for comparison report generation."""

    def test_generate_comparison_report_with_successful_results(self):
        """Test generate_comparison_report with successful results."""
        evaluator = BatchEvaluator()
        results = [
            {
                "experiment_name": "exp1",
                "experiment_id": "id1",
                "metrics": {"faithfulness": 0.95, "answer_relevancy": 0.88},
                "config": {},
            },
            {
                "experiment_name": "exp2",
                "experiment_id": "id2",
                "metrics": {"faithfulness": 0.92, "answer_relevancy": 0.85},
                "config": {},
            },
        ]

        report = evaluator.generate_comparison_report(results)

        assert report["total_experiments"] == 2
        assert report["successful_experiments"] == 2
        assert len(report["experiments"]) == 2
        assert "metric_summary" in report
        assert "faithfulness" in report["metric_summary"]

    def test_handling_of_failed_experiments(self):
        """Test handling of failed experiments."""
        evaluator = BatchEvaluator()
        results = [
            {
                "experiment_name": "exp1",
                "experiment_id": "id1",
                "metrics": {"faithfulness": 0.95},
            },
            {"experiment_name": "exp2", "error": "Failed to create agent"},
        ]

        report = evaluator.generate_comparison_report(results)

        assert report["total_experiments"] == 2
        assert report["successful_experiments"] == 1
        assert report["failed_experiments"] == 1
        assert len(report["experiments"]) == 1  # Only successful ones

    def test_metric_summary_statistics_calculation(self):
        """Test metric summary statistics calculation."""
        evaluator = BatchEvaluator()
        results = [
            {
                "experiment_name": "exp1",
                "metrics": {"faithfulness": 0.95, "answer_relevancy": 0.88},
            },
            {
                "experiment_name": "exp2",
                "metrics": {"faithfulness": 0.92, "answer_relevancy": 0.85},
            },
            {
                "experiment_name": "exp3",
                "metrics": {"faithfulness": 0.98},
            },
        ]

        report = evaluator.generate_comparison_report(results)

        assert "faithfulness" in report["metric_summary"]
        faithfulness_stats = report["metric_summary"]["faithfulness"]
        assert "mean" in faithfulness_stats
        assert "min" in faithfulness_stats
        assert "max" in faithfulness_stats
        assert faithfulness_stats["mean"] == pytest.approx((0.95 + 0.92 + 0.98) / 3, abs=0.01)
        assert faithfulness_stats["min"] == 0.92
        assert faithfulness_stats["max"] == 0.98

    def test_json_output_writing(self):
        """Test JSON output writing - verify report generation (file writing tested in integration)."""
        evaluator = BatchEvaluator()
        results = [
            {
                "experiment_name": "exp1",
                "experiment_id": "id1",
                "metrics": {"faithfulness": 0.95},
            }
        ]

        # Test report generation with output_path
        # File writing itself is tested in integration tests
        report = evaluator.generate_comparison_report(results, output_path="/tmp/report.json")

        assert "total_experiments" in report
        assert report["total_experiments"] == 1

    def test_no_successful_experiments_error(self):
        """Test report generation when all experiments failed."""
        evaluator = BatchEvaluator()
        results = [
            {"experiment_name": "exp1", "error": "Failed"},
            {"experiment_name": "exp2", "error": "Failed"},
        ]

        report = evaluator.generate_comparison_report(results)

        assert "error" in report
        assert "No successful experiments" in report["error"]
