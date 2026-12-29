"""Tests for MIRAGE dataset loader."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.rag_agent.evaluation.datasets.mirage_loader import MIRAGELoader


@pytest.mark.unit
class TestMIRAGELoader:
    """Tests for MIRAGELoader."""

    def test_init(self):
        """Test MIRAGE loader initialization."""
        loader = MIRAGELoader()
        assert loader.cache_dir.name == "mirage"
        assert loader.use_cache is True

    def test_load_dataset_from_file(self):
        """Test loading MIRAGE dataset from file."""
        # Create sample dataset
        sample_data = {
            "questions": [
                {
                    "question": "What is RAG?",
                    "answer": "Retrieval-Augmented Generation",
                    "context_ids": ["doc1", "doc2"],
                    "metadata": {"difficulty": "easy"},
                }
            ],
            "retrieval_pool": {
                "doc1": "RAG is a technique that combines retrieval with generation.",
                "doc2": "Retrieval-Augmented Generation improves LLM responses.",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "mirage_dataset.json"
            with open(dataset_path, "w") as f:
                json.dump(sample_data, f)

            loader = MIRAGELoader(dataset_path=dataset_path, use_cache=False)
            examples = loader.load_dataset()

            assert len(examples) == 1
            assert examples[0].question == "What is RAG?"
            assert examples[0].answer == "Retrieval-Augmented Generation"
            assert len(examples[0].contexts) == 2
            # Check that contexts contain the expected document content
            context_text = " ".join(examples[0].contexts)
            assert "RAG is a technique" in context_text
            assert "Retrieval-Augmented Generation improves" in context_text

    def test_get_retrieval_pool(self):
        """Test retrieval pool access."""
        sample_data = {
            "questions": [{"question": "Test?", "answer": "Answer", "context_ids": []}],
            "retrieval_pool": {
                "doc1": "Document 1",
                "doc2": "Document 2",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "mirage_dataset.json"
            with open(dataset_path, "w") as f:
                json.dump(sample_data, f)

            loader = MIRAGELoader(dataset_path=dataset_path, use_cache=False)
            pool = loader.get_retrieval_pool()

            assert pool is not None
            assert len(pool) == 2
            assert "Document 1" in pool
            assert "Document 2" in pool

    def test_dataset_not_found_raises_error(self):
        """Test that missing dataset raises appropriate error."""
        loader = MIRAGELoader(dataset_path=Path("/nonexistent/path.json"), use_cache=False)
        with pytest.raises(FileNotFoundError, match="MIRAGE dataset not found at specified path"):
            loader.load_dataset()

    def test_get_targeted_retrieval_pool_includes_gt_docs(self):
        """Test that targeted pool includes ground truth documents from examples."""
        sample_data = {
            "questions": [
                {
                    "question": "What is RAG?",
                    "answer": "Retrieval-Augmented Generation",
                    "context_ids": ["doc1", "doc2"],
                    "metadata": {},
                },
                {
                    "question": "What is LLM?",
                    "answer": "Large Language Model",
                    "context_ids": ["doc3"],
                    "metadata": {},
                },
            ],
            "retrieval_pool": {
                "doc1": "RAG is a technique.",
                "doc2": "RAG improves responses.",
                "doc3": "LLM is a language model.",
                "doc4": "Noise document 1.",
                "doc5": "Noise document 2.",
                "doc6": "Noise document 3.",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "mirage_dataset.json"
            with open(dataset_path, "w") as f:
                json.dump(sample_data, f)

            loader = MIRAGELoader(dataset_path=dataset_path, use_cache=False)
            examples = loader.load_dataset()

            # Get targeted pool for first example only
            targeted_pool = loader.get_targeted_retrieval_pool(
                examples=[examples[0]],
                noise_docs=2,
                seed=42,
            )

            # GT docs from first example should be in pool
            assert "RAG is a technique." in targeted_pool
            assert "RAG improves responses." in targeted_pool

            # Pool should have GT docs + noise docs
            assert len(targeted_pool) == 4  # 2 GT + 2 noise

    def test_get_targeted_retrieval_pool_shuffles(self):
        """Test that targeted pool is shuffled (GT docs not at start)."""
        sample_data = {
            "questions": [
                {
                    "question": "Test?",
                    "answer": "Answer",
                    "context_ids": ["gt_doc"],
                    "metadata": {},
                },
            ],
            "retrieval_pool": {
                "gt_doc": "Ground truth content",
                "noise1": "Noise 1",
                "noise2": "Noise 2",
                "noise3": "Noise 3",
                "noise4": "Noise 4",
                "noise5": "Noise 5",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "mirage_dataset.json"
            with open(dataset_path, "w") as f:
                json.dump(sample_data, f)

            loader = MIRAGELoader(dataset_path=dataset_path, use_cache=False)
            examples = loader.load_dataset()

            # Run multiple times to check that shuffling happens
            gt_first_count = 0
            for seed in range(10):
                targeted_pool = loader.get_targeted_retrieval_pool(
                    examples=examples,
                    noise_docs=5,
                    seed=seed,
                )
                if targeted_pool[0] == "Ground truth content":
                    gt_first_count += 1

            # GT shouldn't always be first (would happen ~1/6 of time if shuffled)
            assert gt_first_count < 10, "GT doc is always first - shuffling may not be working"

    def test_get_targeted_retrieval_pool_reproducible_with_seed(self):
        """Test that same seed produces same pool."""
        sample_data = {
            "questions": [
                {
                    "question": "Test?",
                    "answer": "Answer",
                    "context_ids": ["doc1"],
                    "metadata": {},
                },
            ],
            "retrieval_pool": {
                "doc1": "GT doc",
                "doc2": "Noise 2",
                "doc3": "Noise 3",
                "doc4": "Noise 4",
                "doc5": "Noise 5",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "mirage_dataset.json"
            with open(dataset_path, "w") as f:
                json.dump(sample_data, f)

            loader = MIRAGELoader(dataset_path=dataset_path, use_cache=False)
            examples = loader.load_dataset()

            pool1 = loader.get_targeted_retrieval_pool(examples, noise_docs=3, seed=42)
            pool2 = loader.get_targeted_retrieval_pool(examples, noise_docs=3, seed=42)

            assert pool1 == pool2, "Same seed should produce identical pool"

    def test_get_targeted_retrieval_pool_no_duplicates(self):
        """Test that GT docs are not duplicated in pool."""
        sample_data = {
            "questions": [
                {
                    "question": "Test?",
                    "answer": "Answer",
                    "context_ids": ["doc1", "doc2"],
                    "metadata": {},
                },
            ],
            "retrieval_pool": {
                "doc1": "GT doc 1",
                "doc2": "GT doc 2",
                "doc3": "Noise 1",
                "doc4": "Noise 2",
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "mirage_dataset.json"
            with open(dataset_path, "w") as f:
                json.dump(sample_data, f)

            loader = MIRAGELoader(dataset_path=dataset_path, use_cache=False)
            examples = loader.load_dataset()

            targeted_pool = loader.get_targeted_retrieval_pool(
                examples=examples,
                noise_docs=10,  # More than available noise docs
                seed=42,
            )

            # Should have 2 GT + 2 noise (all available), no duplicates
            assert len(targeted_pool) == 4
            assert len(set(targeted_pool)) == 4  # All unique


@pytest.mark.unit
class TestMirageDownloadErrors:
    """A failed HuggingFace download must say why, not just 'dataset not found'."""

    # The module may be imported as "src.rag_agent..." or "rag_agent..."; patch the one in use
    MOD = MIRAGELoader.__module__

    def test_download_failure_cause_is_reported_and_chained(self, tmp_path):
        loader = MIRAGELoader(dataset_path=tmp_path / "missing.json", use_cache=False)
        boom = ConnectionError("hub unreachable")
        with (
            patch(f"{self.MOD}.DATASETS_AVAILABLE", True),
            patch(f"{self.MOD}.load_dataset", side_effect=boom),
        ):
            with pytest.raises(FileNotFoundError) as excinfo:
                loader._download_dataset()
        assert "hub unreachable" in str(excinfo.value)
        assert excinfo.value.__cause__ is boom

    def test_missing_datasets_package_has_no_cause(self, tmp_path):
        loader = MIRAGELoader(dataset_path=tmp_path / "missing.json", use_cache=False)
        with patch(f"{self.MOD}.DATASETS_AVAILABLE", False):
            with pytest.raises(FileNotFoundError) as excinfo:
                loader._download_dataset()
        assert excinfo.value.__cause__ is None
        assert "HuggingFace download failed" not in str(excinfo.value)
