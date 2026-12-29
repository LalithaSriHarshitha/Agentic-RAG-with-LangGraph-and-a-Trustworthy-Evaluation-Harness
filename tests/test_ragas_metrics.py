"""Tests for RAGAS metrics wrapper."""

from unittest.mock import MagicMock, patch

import pytest

# Try to import RAGASMetrics - will fail if RAGAS is not installed
try:
    from src.rag_agent.evaluation.metrics.ragas_metrics import RAGASMetrics

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    RAGASMetrics = None  # type: ignore


@pytest.mark.unit
class TestRAGASMetrics:
    """Tests for RAGASMetrics wrapper."""

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    def test_init(self):
        """Test RAGAS metrics initialization."""
        metrics = RAGASMetrics()
        assert metrics is not None
        assert metrics.llm is None
        assert metrics.embeddings is None

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_metrics(self, mock_evaluate):
        """Test calculating metrics."""
        # Mock RAGAS evaluate function
        mock_results = {
            "faithfulness": 0.9,
            "answer_relevancy": 0.85,
            "context_precision": 0.8,
        }
        mock_evaluate.return_value = mock_results

        metrics = RAGASMetrics()
        result = metrics.calculate_metrics(
            questions=["What is RAG?"],
            answers=["RAG is Retrieval-Augmented Generation"],
            contexts=[["RAG combines retrieval with generation"]],
            ground_truths=["Retrieval-Augmented Generation"],
        )

        assert "scores" in result
        assert "results" in result
        assert "dataset_size" in result
        assert result["dataset_size"] == 1
        mock_evaluate.assert_called_once()

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_faithfulness(self, mock_evaluate):
        """Test calculating faithfulness metric."""
        mock_results = {"faithfulness": [0.9, 0.85]}
        mock_evaluate.return_value = mock_results

        metrics = RAGASMetrics()
        result = metrics.calculate_faithfulness(
            questions=["What is RAG?", "What is LLM?"],
            answers=["Answer 1", "Answer 2"],
            contexts=[["Context 1"], ["Context 2"]],
        )

        assert "scores" in result
        assert "average" in result
        mock_evaluate.assert_called_once()

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_answer_relevancy(self, mock_evaluate):
        """Test calculating answer relevancy metric."""
        mock_results = {"answer_relevancy": [0.9]}
        mock_evaluate.return_value = mock_results

        metrics = RAGASMetrics()
        result = metrics.calculate_answer_relevancy(
            questions=["What is RAG?"],
            answers=["RAG is Retrieval-Augmented Generation"],
        )

        assert "scores" in result
        assert "average" in result
        mock_evaluate.assert_called_once()

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_context_precision(self, mock_evaluate):
        """Test calculating context precision metric."""
        mock_results = {"context_precision": [0.8]}
        mock_evaluate.return_value = mock_results

        metrics = RAGASMetrics()
        result = metrics.calculate_context_precision(
            questions=["What is RAG?"],
            contexts=[["Context 1", "Context 2"]],
            ground_truths=["Answer"],
        )

        assert "scores" in result
        assert "average" in result
        mock_evaluate.assert_called_once()

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_context_recall(self, mock_evaluate):
        """Test calculating context recall metric."""
        mock_results = {"context_recall": [0.75]}
        mock_evaluate.return_value = mock_results

        metrics = RAGASMetrics()
        result = metrics.calculate_context_recall(
            questions=["What is RAG?"],
            contexts=[["Context 1", "Context 2"]],
            ground_truths=["Answer"],
        )

        assert "scores" in result
        assert "average" in result
        mock_evaluate.assert_called_once()

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_context_utilization(self, mock_evaluate):
        """Test calculating context utilization metric."""
        mock_results = {"context_utilization": [0.85]}
        mock_evaluate.return_value = mock_results

        metrics = RAGASMetrics()
        result = metrics.calculate_context_utilization(
            questions=["What is RAG?"],
            answers=["RAG is Retrieval-Augmented Generation"],
            contexts=[["Context 1", "Context 2"]],
        )

        assert "scores" in result
        assert "average" in result
        mock_evaluate.assert_called_once()

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_all_metrics(self, mock_evaluate):
        """Test calculating all metrics."""
        mock_results = {
            "faithfulness": 0.9,
            "answer_relevancy": 0.85,
            "context_precision": 0.8,
            "context_recall": 0.75,
            "context_utilization": 0.85,
        }
        mock_evaluate.return_value = mock_results

        metrics = RAGASMetrics()
        result = metrics.calculate_all_metrics(
            questions=["What is RAG?"],
            answers=["RAG is Retrieval-Augmented Generation"],
            contexts=[["Context 1"]],
            ground_truths=["Answer"],
        )

        assert "scores" in result
        assert "results" in result
        mock_evaluate.assert_called_once()

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.Dataset")
    def test_calculate_metrics_batch_processing(self, mock_dataset, mock_evaluate):
        """Test that large datasets are processed in batches."""
        # Create a mock result object with to_pandas method
        mock_batch_result = MagicMock()
        mock_df = MagicMock()
        mock_df.columns = ["faithfulness", "answer_relevancy"]
        mock_df.__getitem__.return_value = MagicMock()
        mock_df.__getitem__.return_value.dropna.return_value = [0.9, 0.85, 0.88]
        mock_batch_result.to_pandas.return_value = mock_df
        mock_evaluate.return_value = mock_batch_result

        # Create 60 questions to trigger batching (batch_size=25 for datasets <= 100)
        questions = [f"Question {i}" for i in range(60)]
        answers = [f"Answer {i}" for i in range(60)]
        contexts = [[f"Context {i}"] for i in range(60)]

        metrics = RAGASMetrics()
        # Note: batching is handled internally based on dataset size (adaptive batch sizing)
        result = metrics.calculate_all_metrics(
            questions=questions,
            answers=answers,
            contexts=contexts,
        )

        # Should have been called multiple times (batched)
        assert mock_evaluate.call_count >= 2
        assert result["batched"] is True
        assert "scores" in result
        assert result["dataset_size"] == 60

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_metrics_timeout_error(self, mock_evaluate):
        """Test handling of timeout errors during batch processing."""
        # First batch succeeds, second times out, third succeeds
        mock_result = MagicMock()
        mock_df = MagicMock()
        mock_df.columns = ["faithfulness"]
        mock_df.__getitem__.return_value = MagicMock()
        mock_df.__getitem__.return_value.dropna.return_value = [0.9]
        mock_result.to_pandas.return_value = mock_df

        def side_effect(*args, **kwargs):
            call_count = getattr(side_effect, "count", 0)
            side_effect.count = call_count + 1
            if side_effect.count == 2:  # Second batch times out
                raise TimeoutError("Request timed out")
            return mock_result

        mock_evaluate.side_effect = side_effect

        # Create 60 questions to trigger batching (batch_size=25 for datasets <= 100)
        questions = [f"Question {i}" for i in range(60)]
        answers = [f"Answer {i}" for i in range(60)]
        contexts = [[f"Context {j}"] for j in range(60)]

        metrics = RAGASMetrics()
        result = metrics.calculate_all_metrics(
            questions=questions,
            answers=answers,
            contexts=contexts,
        )

        # Should handle timeout gracefully and continue with other batches
        assert "scores" in result
        assert result.get("batched") is True

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_metrics_all_batches_fail(self, mock_evaluate):
        """Test handling when all batches fail."""
        mock_evaluate.side_effect = Exception("All batches failed")

        # Create 60 questions to trigger batching (batch_size=25 for datasets <= 100)
        questions = [f"Question {i}" for i in range(60)]
        answers = [f"Answer {i}" for i in range(60)]
        contexts = [[f"Context {j}"] for j in range(60)]

        metrics = RAGASMetrics()

        # Should raise RuntimeError when all batches fail
        with pytest.raises(RuntimeError, match="All RAGAS metric batches failed"):
            metrics.calculate_all_metrics(
                questions=questions,
                answers=answers,
                contexts=contexts,
            )

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_metrics_non_timeout_exception(self, mock_evaluate):
        """Test handling of non-timeout exceptions during single batch evaluation."""
        mock_evaluate.side_effect = ValueError("Invalid input")

        metrics = RAGASMetrics()

        # For single batch (small dataset), should re-raise the exception
        with pytest.raises(ValueError, match="Invalid input"):
            metrics.calculate_metrics(
                questions=["Question 1"],
                answers=["Answer 1"],
                contexts=[["Context 1"]],
            )

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_metrics_result_extraction_pandas(self, mock_evaluate):
        """Test extracting results using to_pandas method."""
        mock_result = MagicMock()
        mock_df = MagicMock()
        mock_df.columns = ["faithfulness", "answer_relevancy", "context_precision"]
        # Mock pandas Series for each metric
        for col in ["faithfulness", "answer_relevancy", "context_precision"]:
            series_mock = MagicMock()
            series_mock.dropna.return_value = [0.9, 0.85, 0.88]
            mock_df.__getitem__.return_value = series_mock
        mock_result.to_pandas.return_value = mock_df
        mock_evaluate.return_value = mock_result

        metrics = RAGASMetrics()
        result = metrics.calculate_metrics(
            questions=["Q1", "Q2", "Q3"],
            answers=["A1", "A2", "A3"],
            contexts=[["C1"], ["C2"], ["C3"]],
        )

        assert "scores" in result
        assert mock_result.to_pandas.called

    @pytest.mark.skipif(not RAGAS_AVAILABLE, reason="RAGAS not installed")
    @patch("src.rag_agent.evaluation.metrics.ragas_metrics.evaluate")
    def test_calculate_metrics_result_extraction_dict(self, mock_evaluate):
        """Test extracting results from dict format."""
        # Mock result that doesn't have to_pandas, but has scores as dict
        mock_result = MagicMock()
        mock_result.to_pandas.side_effect = Exception("No pandas")
        mock_result.scores = {
            "faithfulness": 0.9,
            "answer_relevancy": 0.85,
        }
        mock_evaluate.return_value = mock_result

        metrics = RAGASMetrics()
        result = metrics.calculate_metrics(
            questions=["Q1"],
            answers=["A1"],
            contexts=[["C1"]],
        )

        assert "scores" in result
        assert result["scores"]["faithfulness"] == 0.9
        assert result["scores"]["answer_relevancy"] == 0.85
