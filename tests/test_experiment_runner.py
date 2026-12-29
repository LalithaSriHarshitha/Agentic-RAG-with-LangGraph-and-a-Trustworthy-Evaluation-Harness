"""Tests for the experiment_runner module."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from rag_agent.evaluation.experiment_runner import (
    DEFAULT_KEY_METRICS,
    DEFAULT_WORKFLOW_METRICS,
    SharedResourcePool,
    compare_results,
    load_mirage_pool,
    print_summary,
    print_verdict,
    run_single_config,
    save_results,
)


@pytest.mark.unit
class TestRunSingleConfig:
    """Tests for run_single_config function."""

    @patch("rag_agent.evaluation.experiment_runner.EvaluationPipeline")
    @patch("rag_agent.evaluation.experiment_runner.create_rag_agent")
    def test_run_single_config_success(self, mock_create_agent, mock_pipeline_class):
        """Test successful single config run."""
        # Setup mocks
        mock_agent = MagicMock()
        mock_create_agent.return_value = mock_agent

        mock_pipeline = MagicMock()
        mock_pipeline.run_evaluation.return_value = {
            "metrics": {"faithfulness": 0.85, "answer_relevancy": 0.90},
            "experiment_id": "test_exp_123",
        }
        mock_pipeline_class.return_value = mock_pipeline

        mock_dataset = MagicMock()
        pool_docs = [Document(page_content="Test doc")]

        config = {
            "description": "Test config",
            "enable_hyde": True,
            "enable_hybrid_retrieval": False,
        }

        result = run_single_config(
            config_name="test_config",
            config=config,
            pool_docs=pool_docs,
            dataset=mock_dataset,
            provider="openai",
            model_name="gpt-4o-mini",
            num_examples=5,
            experiment_prefix="test",
            verbose=False,
        )

        assert "metrics" in result
        assert result["metrics"]["faithfulness"] == 0.85
        assert result["experiment_id"] == "test_exp_123"
        assert "elapsed_time" in result
        mock_create_agent.assert_called_once()
        mock_pipeline.run_evaluation.assert_called_once()

    @patch("rag_agent.evaluation.experiment_runner.create_rag_agent")
    def test_run_single_config_error(self, mock_create_agent):
        """Test error handling in single config run."""
        mock_create_agent.side_effect = ValueError("Test error")

        result = run_single_config(
            config_name="error_config",
            config={},
            pool_docs=[],
            dataset=MagicMock(),
            provider="openai",
            model_name="gpt-4o-mini",
            num_examples=5,
            verbose=False,
        )

        assert "error" in result
        assert "Test error" in result["error"]
        assert result["config_name"] == "error_config"


@pytest.mark.unit
class TestCompareResults:
    """Tests for compare_results function."""

    def test_compare_results_basic(self):
        """Test basic result comparison."""
        results = {
            "baseline": {
                "metrics": {
                    "faithfulness": 0.80,
                    "answer_relevancy": 0.75,
                    "context_precision": 0.70,
                    "context_recall": 0.65,
                },
                "experiment_id": "baseline_123",
                "elapsed_time": 100.0,
            },
            "with_feature": {
                "metrics": {
                    "faithfulness": 0.90,
                    "answer_relevancy": 0.80,
                    "context_precision": 0.72,
                    "context_recall": 0.60,
                },
                "experiment_id": "feature_123",
                "elapsed_time": 120.0,
            },
        }

        comparison = compare_results(results, baseline_key="baseline", test_name="test_eval")

        assert comparison["test"] == "test_eval"
        assert "timestamp" in comparison
        assert "baseline" in comparison["configurations"]
        assert "with_feature" in comparison["configurations"]
        assert "comparison" in comparison
        assert "summary" in comparison

        # Check for improvement detection (faithfulness went from 0.80 to 0.90)
        assert "with_feature_faithfulness" in comparison["comparison"]
        faith_comp = comparison["comparison"]["with_feature_faithfulness"]
        assert faith_comp["diff"] == pytest.approx(0.10, abs=0.01)
        assert faith_comp["improvement"] is True

    def test_compare_results_regression_detection(self):
        """Test regression detection in comparison."""
        results = {
            "baseline": {"metrics": {"faithfulness": 0.90}, "experiment_id": "b"},
            "worse": {"metrics": {"faithfulness": 0.70}, "experiment_id": "w"},
        }

        comparison = compare_results(results, baseline_key="baseline")

        faith_comp = comparison["comparison"]["worse_faithfulness"]
        assert faith_comp["regression"] is True
        assert "worse_faithfulness" in comparison["summary"]["regressions"]

    def test_compare_results_stable_detection(self):
        """Test stable metric detection (within threshold)."""
        results = {
            "baseline": {"metrics": {"faithfulness": 0.80}, "experiment_id": "b"},
            "same": {"metrics": {"faithfulness": 0.82}, "experiment_id": "s"},
        }

        comparison = compare_results(results, baseline_key="baseline")

        faith_comp = comparison["comparison"]["same_faithfulness"]
        # 0.02 diff is within 0.05 threshold
        assert faith_comp["improvement"] is False
        assert faith_comp["regression"] is False
        assert "same_faithfulness" in comparison["summary"]["stable"]

    def test_compare_results_baseline_error(self):
        """Test handling of baseline error."""
        results = {"baseline": {"error": "Test error"}}

        comparison = compare_results(results, baseline_key="baseline")

        assert "error" in comparison
        assert "Baseline" in comparison["error"]

    def test_compare_results_custom_thresholds(self):
        """Test custom improvement/regression thresholds."""
        results = {
            "baseline": {"metrics": {"faithfulness": 0.80}, "experiment_id": "b"},
            "test": {"metrics": {"faithfulness": 0.82}, "experiment_id": "t"},
        }

        # With default threshold (0.05), 0.02 diff should be stable
        comparison = compare_results(results)
        assert comparison["comparison"]["test_faithfulness"]["improvement"] is False

        # With lower threshold (0.01), 0.02 diff should be improvement
        comparison = compare_results(results, improvement_threshold=0.01)
        assert comparison["comparison"]["test_faithfulness"]["improvement"] is True


@pytest.mark.unit
class TestSaveResults:
    """Tests for save_results function."""

    def test_save_results_creates_file(self):
        """Test that save_results creates a JSON file."""
        comparison = {
            "test": "test_eval",
            "timestamp": "2024-01-01T00:00:00",
            "configurations": {"baseline": {"metrics": {}}},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = save_results(comparison, tmpdir, prefix="test")

            assert output_path.exists()
            assert output_path.suffix == ".json"
            assert output_path.name.startswith("test_")

            # Verify content
            with open(output_path) as f:
                saved = json.load(f)
            assert saved["test"] == "test_eval"

    def test_save_results_creates_directory(self):
        """Test that save_results creates output directory if needed."""
        comparison = {"test": "test"}

        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = Path(tmpdir) / "new_subdir"
            output_path = save_results(comparison, new_dir)

            assert new_dir.exists()
            assert output_path.exists()


@pytest.mark.unit
class TestPrintSummary:
    """Tests for print_summary function."""

    def test_print_summary_with_comparison(self, capsys):
        """Test print_summary outputs expected content."""
        comparison = {
            "total_elapsed_time": 120.5,
            "configurations": {
                "baseline": {"metrics": {"faithfulness": 0.80, "answer_relevancy": 0.75}},
                "test": {"metrics": {"faithfulness": 0.90}},
            },
            "comparison": {
                "test_faithfulness": {
                    "baseline": 0.80,
                    "test": 0.90,
                    "diff": 0.10,
                    "pct_change": 12.5,
                    "improvement": True,
                    "regression": False,
                }
            },
            "summary": {"improvements": ["test_faithfulness"], "regressions": [], "stable": []},
        }

        print_summary(comparison, baseline_key="baseline")

        captured = capsys.readouterr()
        assert "BASELINE" in captured.out
        assert "faithfulness" in captured.out
        assert "IMPROVEMENTS" in captured.out

    def test_print_summary_with_error(self, capsys):
        """Test print_summary handles error case."""
        comparison = {"error": "Test error message"}

        print_summary(comparison)

        captured = capsys.readouterr()
        assert "ERROR" in captured.out
        assert "Test error" in captured.out


@pytest.mark.unit
class TestPrintVerdict:
    """Tests for print_verdict function."""

    def test_verdict_with_regressions(self, capsys):
        """Test verdict with regressions."""
        summary = {"regressions": ["metric1"], "improvements": [], "stable": []}

        print_verdict(summary, test_name="TEST")

        captured = capsys.readouterr()
        assert "REGRESSIONS DETECTED" in captured.out

    def test_verdict_with_improvements(self, capsys):
        """Test verdict with improvements."""
        summary = {"regressions": [], "improvements": ["metric1"], "stable": []}

        print_verdict(summary, test_name="TEST")

        captured = capsys.readouterr()
        assert "PASSED" in captured.out
        assert "improvements" in captured.out

    def test_verdict_stable(self, capsys):
        """Test verdict when all stable."""
        summary = {"regressions": [], "improvements": [], "stable": ["metric1"]}

        print_verdict(summary, test_name="TEST")

        captured = capsys.readouterr()
        assert "PASSED" in captured.out
        assert "maintain" in captured.out


@pytest.mark.unit
class TestLoadMiragePool:
    """Tests for load_mirage_pool function."""

    @patch("rag_agent.evaluation.experiment_runner.MIRAGELoader")
    def test_load_mirage_pool(self, mock_loader_class):
        """Test loading MIRAGE dataset and building pool."""
        # Setup mock
        mock_loader = MagicMock()
        mock_example = MagicMock()
        mock_example.contexts = ["doc1", "doc2"]
        mock_loader.get_examples.return_value = [mock_example, mock_example]
        mock_loader.get_targeted_retrieval_pool.return_value = ["doc1", "doc2", "noise1"]
        mock_loader_class.return_value = mock_loader

        dataset, pool_docs = load_mirage_pool(num_examples=2, noise_docs=1, verbose=False)

        assert dataset == mock_loader
        assert len(pool_docs) == 3
        mock_loader.get_examples.assert_called_once()
        mock_loader.get_targeted_retrieval_pool.assert_called_once()


@pytest.mark.unit
class TestDefaultMetrics:
    """Tests for default metric constants."""

    def test_default_key_metrics(self):
        """Test default key metrics are defined."""
        assert "faithfulness" in DEFAULT_KEY_METRICS
        assert "answer_relevancy" in DEFAULT_KEY_METRICS
        assert "context_precision" in DEFAULT_KEY_METRICS
        assert "context_recall" in DEFAULT_KEY_METRICS

    def test_default_workflow_metrics(self):
        """Test default workflow metrics are defined."""
        assert len(DEFAULT_WORKFLOW_METRICS) > 0
        assert all(isinstance(m, str) for m in DEFAULT_WORKFLOW_METRICS)


@pytest.mark.unit
class TestSharedResourcePool:
    """Tests for SharedResourcePool class."""

    @patch("rag_agent.document_loader.create_vector_store")
    @patch("rag_agent.document_loader.split_documents")
    @patch("rag_agent.evaluation.experiment_runner.get_embeddings_from_config")
    def test_shared_resource_pool_initialization(
        self, mock_get_embeddings, mock_split, mock_create_store
    ):
        """Test SharedResourcePool initialization."""
        mock_embeddings = MagicMock()
        mock_get_embeddings.return_value = mock_embeddings

        mock_docs = [Document(page_content="Test")]
        mock_split.return_value = mock_docs

        mock_store = MagicMock()
        mock_create_store.return_value = mock_store

        pool = SharedResourcePool(
            documents=[Document(page_content="Test")],
            embeddings_provider="openai",
        )

        assert pool.embeddings == mock_embeddings
        assert pool.vectorstore == mock_store
        assert pool.doc_splits == mock_docs


@pytest.mark.unit
class TestRunSingleConfigParallel:
    """Tests for run_single_config with parallel execution parameters."""

    @patch("rag_agent.evaluation.experiment_runner.EvaluationPipeline")
    @patch("rag_agent.evaluation.experiment_runner.create_rag_agent")
    def test_run_single_config_with_max_workers(self, mock_create_agent, mock_pipeline_class):
        """Test run_single_config with max_workers parameter."""
        mock_agent = MagicMock()
        mock_create_agent.return_value = mock_agent

        mock_pipeline = MagicMock()
        mock_pipeline.run_evaluation.return_value = {
            "metrics": {"faithfulness": 0.85},
            "experiment_id": "test_exp_123",
        }
        mock_pipeline_class.return_value = mock_pipeline

        mock_dataset = MagicMock()
        pool_docs = [Document(page_content="Test doc")]

        result = run_single_config(
            "test_config",
            {"description": "Test"},
            pool_docs,
            mock_dataset,
            "openai",
            "gpt-4o-mini",
            5,
            max_workers=4,
        )

        # Verify run_evaluation was called with max_concurrent_queries
        call_kwargs = mock_pipeline.run_evaluation.call_args[1]
        assert call_kwargs.get("max_concurrent_queries") == 4
        assert "metrics" in result
