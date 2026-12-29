"""Tests for base dataset loader."""

import tempfile
from pathlib import Path

import pytest

from src.rag_agent.evaluation.datasets.base_loader import (
    BaseDatasetLoader,
    DatasetExample,
)


class ConcreteLoader(BaseDatasetLoader):
    """Concrete implementation for testing."""

    def load_dataset(self, split: str = "test", **kwargs):
        """Load test dataset."""
        return [
            DatasetExample(
                question="What is RAG?",
                ground_truth_answer="Retrieval-Augmented Generation",
                contexts=["RAG is a technique..."],
                metadata={"difficulty": "easy"},
            )
        ]

    def get_retrieval_pool(self):
        """Get test retrieval pool."""
        return ["RAG is a technique..."]


@pytest.mark.unit
class TestDatasetExample:
    """Tests for DatasetExample."""

    def test_init(self):
        """Test DatasetExample initialization."""
        ex = DatasetExample(
            question="Test question",
            ground_truth_answer="Test answer",
            contexts=["Context 1"],
            metadata={"key": "value"},
        )
        assert ex.question == "Test question"
        assert ex.ground_truth_answer == "Test answer"
        assert ex.contexts == ["Context 1"]
        assert ex.metadata == {"key": "value"}

    def test_init_minimal(self):
        """Test DatasetExample with minimal args."""
        ex = DatasetExample(question="Test question")
        assert ex.question == "Test question"
        assert ex.ground_truth_answer is None
        assert ex.contexts == []
        assert ex.metadata == {}


@pytest.mark.unit
class TestBaseDatasetLoader:
    """Tests for BaseDatasetLoader."""

    def test_init_default_cache(self):
        """Test loader initialization with default cache."""
        loader = ConcreteLoader()
        assert loader.cache_dir.exists()

    def test_init_custom_cache(self):
        """Test loader initialization with custom cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "custom_cache"
            loader = ConcreteLoader(cache_dir=cache_dir)
            assert loader.cache_dir == cache_dir
            assert loader.cache_dir.exists()

    def test_load_dataset(self):
        """Test dataset loading."""
        loader = ConcreteLoader()
        examples = loader.load_dataset()
        assert len(examples) == 1
        assert examples[0].question == "What is RAG?"

    def test_get_questions(self):
        """Test question extraction."""
        loader = ConcreteLoader()
        questions = loader.get_questions()
        assert questions == ["What is RAG?"]

    def test_get_ground_truth_answers(self):
        """Test ground truth answer extraction."""
        loader = ConcreteLoader()
        answers = loader.get_ground_truth_answers()
        assert answers == ["Retrieval-Augmented Generation"]

    def test_get_contexts(self):
        """Test context extraction."""
        loader = ConcreteLoader()
        contexts = loader.get_contexts()
        assert contexts == [["RAG is a technique..."]]

    def test_get_retrieval_pool(self):
        """Test retrieval pool access."""
        loader = ConcreteLoader()
        pool = loader.get_retrieval_pool()
        assert pool is not None
        assert len(pool) == 1
        assert pool[0] == "RAG is a technique..."

    def test_cache_operations(self):
        """Test cache save and load."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "test_cache"
            loader = ConcreteLoader(cache_dir=cache_dir)

            # Save to cache
            test_data = {"key": "value", "number": 42}
            loader._save_to_cache("test_key", test_data)

            # Load from cache
            loaded_data = loader._load_from_cache("test_key")
            assert loaded_data == test_data

            # Test non-existent cache
            assert loader._load_from_cache("nonexistent") is None
