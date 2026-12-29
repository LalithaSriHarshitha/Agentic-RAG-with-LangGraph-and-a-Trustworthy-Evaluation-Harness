"""Base dataset loader interface for evaluation datasets."""

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class DatasetExample(BaseModel):
    """Represents a single example in a dataset."""

    question: str
    answer: str | None = None
    ground_truth_answer: str | None = None  # Alias for answer
    contexts: list[str] = []
    metadata: dict[str, Any] = {}

    def __init__(self, **data):
        """Initialize DatasetExample with backward compatibility."""
        # Support both 'answer' and 'ground_truth_answer'
        if "ground_truth_answer" in data and "answer" not in data:
            data["answer"] = data["ground_truth_answer"]
        elif "answer" in data and "ground_truth_answer" not in data:
            data["ground_truth_answer"] = data["answer"]

        # Handle list answers (convert to string)
        if "answer" in data and isinstance(data["answer"], list):
            data["answer"] = ", ".join(str(a) for a in data["answer"])
        if "ground_truth_answer" in data and isinstance(data["ground_truth_answer"], list):
            data["ground_truth_answer"] = ", ".join(str(a) for a in data["ground_truth_answer"])

        super().__init__(**data)


class BaseDatasetLoader(ABC):
    """Abstract base class for dataset loaders.

    All dataset loaders must implement this interface to ensure
    consistent evaluation across different datasets.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        use_cache: bool = True,
    ):
        """Initialize the dataset loader.

        Args:
            cache_dir: Directory to cache loaded datasets. Defaults to
                ~/.cache/rag_agent/datasets/{dataset_name}
            use_cache: Whether to use cached datasets if available.
        """
        self.cache_dir = cache_dir or self._default_cache_dir()
        self.use_cache = use_cache
        self._dataset: list[DatasetExample] | None = None
        self._retrieval_pool: list[str] | None = None
        # Ensure cache directory exists
        self._ensure_cache_dir()

    def _default_cache_dir(self) -> Path:
        """Get the default cache directory for this dataset.

        Returns:
            Path to the default cache directory.
        """
        home = Path.home()
        dataset_name = self.__class__.__name__.lower().replace("loader", "")
        return home / ".cache" / "rag_agent" / "datasets" / dataset_name

    @abstractmethod
    def load_dataset(self) -> list[DatasetExample]:
        """Load the dataset.

        This method should:
        1. Check cache if use_cache is True
        2. Download/load dataset if not cached
        3. Parse dataset into DatasetExample objects
        4. Cache the dataset if use_cache is True

        Returns:
            List of DatasetExample objects.
        """
        pass

    def get_questions(self) -> list[str]:
        """Get all questions from the dataset.

        Returns:
            List of question strings.
        """
        if self._dataset is None:
            self._dataset = self.load_dataset()
        return [example.question for example in self._dataset]

    def get_ground_truth_answers(self) -> list[str | None]:
        """Get all ground truth answers from the dataset.

        Returns:
            List of answer strings (may contain None if answer not available).
        """
        if self._dataset is None:
            self._dataset = self.load_dataset()
        return [example.answer for example in self._dataset]

    def get_contexts(self) -> list[list[str]]:
        """Get all context documents for each example.

        Returns:
            List of context lists, one per example.
        """
        if self._dataset is None:
            self._dataset = self.load_dataset()
        return [example.contexts for example in self._dataset]

    def get_retrieval_pool(self) -> list[str] | None:
        """Get the retrieval pool for the dataset.

        Some datasets (like MIRAGE) have a separate retrieval pool
        that should be indexed for evaluation.

        Returns:
            List of retrieval pool documents, or None if not applicable.
        """
        return self._retrieval_pool

    def get_examples(self) -> list[DatasetExample]:
        """Get all dataset examples.

        Returns:
            List of DatasetExample objects.
        """
        if self._dataset is None:
            self._dataset = self.load_dataset()
        return self._dataset

    def get_example(self, index: int) -> DatasetExample:
        """Get a specific example by index.

        Args:
            index: Index of the example to retrieve.

        Returns:
            DatasetExample at the given index.

        Raises:
            IndexError: If index is out of range.
        """
        if self._dataset is None:
            self._dataset = self.load_dataset()
        if index < 0 or index >= len(self._dataset):
            raise IndexError(f"Index {index} out of range for dataset of size {len(self._dataset)}")
        return self._dataset[index]

    def __len__(self) -> int:
        """Get the number of examples in the dataset.

        Returns:
            Number of examples.
        """
        if self._dataset is None:
            self._dataset = self.load_dataset()
        return len(self._dataset)

    def __getitem__(self, index: int) -> DatasetExample:
        """Get an example by index.

        Args:
            index: Index of the example.

        Returns:
            DatasetExample at the given index.
        """
        return self.get_example(index)

    def _ensure_cache_dir(self) -> Path:
        """Ensure the cache directory exists.

        Returns:
            Path to the cache directory.
        """
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir

    def _get_cache_path(self, filename: str) -> Path:
        """Get the path to a cached file.

        Args:
            filename: Name of the cached file.

        Returns:
            Path to the cached file.
        """
        return self._ensure_cache_dir() / filename

    def _save_to_cache(self, key: str, data: Any) -> None:
        """Save data to cache.

        Args:
            key: Cache key (filename without extension).
            data: Data to cache (must be JSON-serializable).
        """
        cache_path = self._get_cache_path(f"{key}.json")
        with open(cache_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load_from_cache(self, key: str) -> Any | None:
        """Load data from cache.

        Args:
            key: Cache key (filename without extension).

        Returns:
            Cached data, or None if not found.
        """
        cache_path = self._get_cache_path(f"{key}.json")
        if not cache_path.exists():
            return None
        try:
            with open(cache_path) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
