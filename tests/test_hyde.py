"""Unit tests for HyDE integration."""

from unittest.mock import MagicMock

import pytest

from rag_agent.retrieval.hyde import HyDEExpander, SmartHyDERouter


@pytest.mark.unit
class TestSmartHyDERouter:
    """Test SmartHyDERouter."""

    def test_should_use_hyde_factual(self):
        """Test router decision for factual queries."""
        router = SmartHyDERouter()
        result = router.should_use_hyde("What is the capital of France?")
        # Should return tuple of (bool, str, dict) or similar
        assert isinstance(result, tuple)
        assert len(result) >= 2
        assert isinstance(result[0], bool)  # use_hyde
        assert isinstance(result[1], str)  # query_type

    def test_should_use_hyde_definitional(self):
        """Test router decision for definitional queries."""
        router = SmartHyDERouter()
        result = router.should_use_hyde("What is machine learning?")
        assert isinstance(result, tuple)
        assert len(result) >= 2
        assert isinstance(result[0], bool)
        assert isinstance(result[1], str)

    def test_should_use_hyde_procedural(self):
        """Test router decision for procedural queries."""
        router = SmartHyDERouter()
        result = router.should_use_hyde("How do I install Python?")
        assert isinstance(result, tuple)
        assert len(result) >= 2
        assert isinstance(result[0], bool)
        assert isinstance(result[1], str)


@pytest.mark.unit
class TestHyDEExpander:
    """Test HyDEExpander."""

    def test_expand(self):
        """Test HyDE expansion."""
        # Mock LLM response
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "This is a hypothetical document about the query."
        mock_llm.invoke.return_value = mock_response

        expander = HyDEExpander(llm=mock_llm, temperature=0.1, max_tokens=120)
        result = expander.expand("What is RAG?")

        assert isinstance(result, str)
        assert len(result) > 0
        mock_llm.invoke.assert_called_once()

    def test_expand_with_caching(self):
        """Test HyDE expansion with caching enabled."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Cached expansion"
        mock_llm.invoke.return_value = mock_response

        expander = HyDEExpander(llm=mock_llm, temperature=0.1, max_tokens=120, enable_caching=True)

        # First call
        result1 = expander.expand("What is RAG?")
        # Second call should use cache (no additional LLM call)
        result2 = expander.expand("What is RAG?")

        assert result1 == result2
        # Should only call LLM once due to caching
        assert mock_llm.invoke.call_count == 1
