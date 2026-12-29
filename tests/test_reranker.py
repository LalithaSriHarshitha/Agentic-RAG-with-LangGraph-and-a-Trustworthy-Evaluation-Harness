"""Unit tests for cross-encoder reranker."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from rag_agent.retrieval.reranker import CrossEncoderReranker


@pytest.mark.unit
class TestCrossEncoderReranker:
    """Tests for CrossEncoderReranker class."""

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_init_default_model(self, mock_cross_encoder_class):
        """Test initialization with default model name."""
        mock_model = MagicMock()
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()

        assert reranker.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert reranker.model == mock_model
        mock_cross_encoder_class.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L-6-v2")

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_init_custom_model(self, mock_cross_encoder_class):
        """Test initialization with custom model name."""
        mock_model = MagicMock()
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker(model_name="custom-model")

        assert reranker.model_name == "custom-model"
        assert reranker.model == mock_model
        mock_cross_encoder_class.assert_called_once_with("custom-model")

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_init_model_failure(self, mock_cross_encoder_class):
        """Test initialization handles model loading failure."""
        mock_cross_encoder_class.side_effect = Exception("Model not found")

        with pytest.raises(RuntimeError, match="Failed to initialize cross-encoder model"):
            CrossEncoderReranker(model_name="invalid-model")

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_empty_documents(self, mock_cross_encoder_class):
        """Test rerank with empty document list."""
        mock_model = MagicMock()
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()
        result = reranker.rerank("query", [])

        assert result == []
        mock_model.predict.assert_not_called()

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_single_document(self, mock_cross_encoder_class):
        """Test reranking with single document."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.8]
        mock_cross_encoder_class.return_value = mock_model

        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        reranker = CrossEncoderReranker()
        result = reranker.rerank("test query", documents)

        assert len(result) == 1
        assert result[0].page_content == "Test document"
        assert result[0].metadata["rerank_score"] == 0.8
        assert result[0].metadata["reranker_model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert result[0].metadata["reranker_method"] == "cross_encoder"
        assert result[0].metadata["source"] == "test"  # Original metadata preserved
        mock_model.predict.assert_called_once_with([["test query", "Test document"]])

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_multiple_documents(self, mock_cross_encoder_class):
        """Test reranking with multiple documents."""
        mock_model = MagicMock()
        # Return scores in descending order to test sorting
        mock_model.predict.return_value = [0.5, 0.9, 0.3, 0.7]
        mock_cross_encoder_class.return_value = mock_model

        documents = [
            Document(page_content="doc1", metadata={"id": 1}),
            Document(page_content="doc2", metadata={"id": 2}),
            Document(page_content="doc3", metadata={"id": 3}),
            Document(page_content="doc4", metadata={"id": 4}),
        ]

        reranker = CrossEncoderReranker()
        result = reranker.rerank("query", documents)

        assert len(result) == 4
        # Should be sorted by score descending: 0.9, 0.7, 0.5, 0.3
        assert result[0].page_content == "doc2"  # Highest score (0.9)
        assert result[0].metadata["rerank_score"] == 0.9
        assert result[1].page_content == "doc4"  # Second highest (0.7)
        assert result[1].metadata["rerank_score"] == 0.7
        assert result[2].page_content == "doc1"  # Third (0.5)
        assert result[2].metadata["rerank_score"] == 0.5
        assert result[3].page_content == "doc3"  # Lowest (0.3)
        assert result[3].metadata["rerank_score"] == 0.3

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_respects_top_k(self, mock_cross_encoder_class):
        """Test rerank respects top_k parameter."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.8, 0.7, 0.6, 0.5]
        mock_cross_encoder_class.return_value = mock_model

        documents = [Document(page_content=f"doc{i}", metadata={"id": i}) for i in range(5)]

        reranker = CrossEncoderReranker()
        result = reranker.rerank("query", documents, top_k=3)

        assert len(result) == 3
        assert all(doc.metadata["rerank_score"] >= 0.7 for doc in result)

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_top_k_larger_than_documents(self, mock_cross_encoder_class):
        """Test rerank when top_k is larger than number of documents."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.8, 0.6]
        mock_cross_encoder_class.return_value = mock_model

        documents = [
            Document(page_content="doc1", metadata={"id": 1}),
            Document(page_content="doc2", metadata={"id": 2}),
        ]

        reranker = CrossEncoderReranker()
        result = reranker.rerank("query", documents, top_k=10)

        assert len(result) == 2  # Should return all documents, not 10

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_preserves_metadata(self, mock_cross_encoder_class):
        """Test rerank preserves original document metadata."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.8]
        mock_cross_encoder_class.return_value = mock_model

        documents = [
            Document(
                page_content="Test",
                metadata={"source": "test.txt", "page": 1, "custom": "value"},
            )
        ]

        reranker = CrossEncoderReranker()
        result = reranker.rerank("query", documents)

        assert result[0].metadata["source"] == "test.txt"
        assert result[0].metadata["page"] == 1
        assert result[0].metadata["custom"] == "value"
        assert result[0].metadata["rerank_score"] == 0.8

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_with_no_model(self, mock_cross_encoder_class):
        """Test rerank raises error when model is not initialized."""
        mock_model = MagicMock()
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()
        reranker.model = None

        documents = [Document(page_content="Test", metadata={})]

        with pytest.raises(ValueError, match="Cross-encoder model not initialized"):
            reranker.rerank("query", documents)

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_with_cross_encoder_internal(self, mock_cross_encoder_class):
        """Test internal _rerank_with_cross_encoder method."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.8, 0.6]
        mock_cross_encoder_class.return_value = mock_model

        documents = [
            Document(page_content="doc1", metadata={"id": 1}),
            Document(page_content="doc2", metadata={"id": 2}),
        ]

        reranker = CrossEncoderReranker()
        result = reranker._rerank_with_cross_encoder("query", documents, top_k=2)

        assert len(result) == 2
        mock_model.predict.assert_called_once_with([["query", "doc1"], ["query", "doc2"]])

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_with_cross_encoder_no_model(self, mock_cross_encoder_class):
        """Test internal method raises error when model is None."""
        mock_model = MagicMock()
        mock_cross_encoder_class.return_value = mock_model

        reranker = CrossEncoderReranker()
        reranker.model = None

        documents = [Document(page_content="Test", metadata={})]

        with pytest.raises(ValueError, match="Cross-encoder model not initialized"):
            reranker._rerank_with_cross_encoder("query", documents)

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_scores_as_floats(self, mock_cross_encoder_class):
        """Test that rerank scores are stored as floats in metadata."""
        mock_model = MagicMock()
        # Return list to test float conversion
        mock_model.predict.return_value = [0.8, 0.6]
        mock_cross_encoder_class.return_value = mock_model

        documents = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
        ]

        reranker = CrossEncoderReranker()
        result = reranker.rerank("query", documents)

        assert isinstance(result[0].metadata["rerank_score"], float)
        assert isinstance(result[1].metadata["rerank_score"], float)
        assert result[0].metadata["rerank_score"] == 0.8
        assert result[1].metadata["rerank_score"] == 0.6

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_query_document_pairs(self, mock_cross_encoder_class):
        """Test that query-document pairs are correctly formatted."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.5, 0.3]
        mock_cross_encoder_class.return_value = mock_model

        documents = [
            Document(page_content="First document content", metadata={}),
            Document(page_content="Second document content", metadata={}),
        ]

        reranker = CrossEncoderReranker()
        reranker.rerank("test query", documents)

        # Verify pairs are formatted correctly
        expected_pairs = [
            ["test query", "First document content"],
            ["test query", "Second document content"],
        ]
        mock_model.predict.assert_called_once_with(expected_pairs)

    @patch("rag_agent.retrieval.reranker.CrossEncoder")
    def test_rerank_empty_document_content(self, mock_cross_encoder_class):
        """Test rerank handles documents with empty content."""
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.5]
        mock_cross_encoder_class.return_value = mock_model

        documents = [Document(page_content="", metadata={"id": 1})]

        reranker = CrossEncoderReranker()
        result = reranker.rerank("query", documents)

        assert len(result) == 1
        assert result[0].page_content == ""
        mock_model.predict.assert_called_once_with([["query", ""]])
