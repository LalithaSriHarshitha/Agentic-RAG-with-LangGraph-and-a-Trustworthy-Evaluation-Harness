"""MIRAGE dataset loader for RAG evaluation.

MIRAGE (Metric-Intensive Benchmark for Retrieval-Augmented Generation Evaluation)
is a question-answering dataset designed for RAG evaluation with 7,560 curated
instances mapped to a retrieval pool of 37,800 entries.

Reference: https://arxiv.org/abs/2504.17137
GitHub: https://github.com/nlpai-lab/MIRAGE
"""

import json
from pathlib import Path

try:
    from datasets import load_dataset

    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    load_dataset = None

from .base_loader import BaseDatasetLoader, DatasetExample


class MIRAGELoader(BaseDatasetLoader):
    """Loader for the MIRAGE dataset."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        use_cache: bool = True,
        dataset_path: Path | None = None,
    ):
        """Initialize MIRAGE dataset loader.

        Args:
            cache_dir: Directory to cache loaded datasets.
            use_cache: Whether to use cached datasets if available.
            dataset_path: Optional path to pre-downloaded dataset files.
                If not provided, will attempt to download or use cached version.
        """
        super().__init__(cache_dir=cache_dir, use_cache=use_cache)
        self.dataset_path = dataset_path

    def _default_cache_dir(self) -> Path:
        """Get the default cache directory for MIRAGE dataset."""
        home = Path.home()
        return home / ".cache" / "rag_agent" / "datasets" / "mirage"

    def load_dataset(self) -> list[DatasetExample]:
        """Load the MIRAGE dataset.

        The dataset should be in JSON format with the following structure:
        {
            "questions": [
                {
                    "question": "...",
                    "answer": "...",
                    "context_ids": [...],
                    "metadata": {...}
                }
            ],
            "retrieval_pool": {
                "doc_id": "document text..."
            }
        }

        Returns:
            List of DatasetExample objects.
        """
        # Check cache first
        if self.use_cache:
            cached = self._load_from_cache("mirage_dataset")
            if cached is not None:
                self._dataset = [DatasetExample(**ex) for ex in cached.get("examples", [])]
                self._retrieval_pool = cached.get("retrieval_pool", [])
                return self._dataset

        # Load from dataset path or download
        if self.dataset_path:
            # Explicit path provided - must exist
            if self.dataset_path.exists():
                data = self._load_from_file(self.dataset_path)
            else:
                raise FileNotFoundError(
                    f"MIRAGE dataset not found at specified path: {self.dataset_path}"
                )
        else:
            # Try to find dataset in cache or default location
            default_path = self.cache_dir / "mirage_dataset.json"
            if default_path.exists():
                data = self._load_from_file(default_path)
            else:
                # Try to download from HuggingFace or GitHub
                data = self._download_dataset()

        # Parse dataset
        examples = []
        retrieval_pool = data.get("retrieval_pool", {})

        for item in data.get("questions", []):
            question = item.get("question", "")
            answer = item.get("answer", "")
            context_ids = item.get("context_ids", [])
            metadata = item.get("metadata", {})

            # Get contexts from retrieval pool
            contexts = [
                retrieval_pool.get(doc_id, "") for doc_id in context_ids if doc_id in retrieval_pool
            ]

            examples.append(
                DatasetExample(
                    question=question,
                    answer=answer,
                    ground_truth_answer=answer,
                    contexts=contexts,
                    metadata={
                        **metadata,
                        "context_ids": context_ids,
                        "dataset": "mirage",
                    },
                )
            )

        # Store retrieval pool as list of strings
        self._retrieval_pool = list(retrieval_pool.values())

        # Cache the dataset
        if self.use_cache:
            self._save_to_cache(
                "mirage_dataset",
                {
                    "examples": [ex.model_dump() for ex in examples],
                    "retrieval_pool": self._retrieval_pool,
                },
            )

        self._dataset = examples
        return examples

    def _load_from_file(self, file_path: Path) -> dict:
        """Load dataset from JSON file.

        Args:
            file_path: Path to the dataset JSON file.

        Returns:
            Parsed dataset dictionary.
        """
        with open(file_path) as f:
            return json.load(f)

    def _download_dataset(self) -> dict:
        """Download MIRAGE dataset from HuggingFace or GitHub.

        Returns:
            Parsed dataset dictionary.

        Raises:
            FileNotFoundError: If dataset cannot be downloaded.
        """
        # Try HuggingFace first
        download_error: Exception | None = None
        if DATASETS_AVAILABLE:
            try:
                print("Attempting to download MIRAGE from HuggingFace...")
                dataset = load_dataset("nlpai-lab/MIRAGE")
                return self._convert_huggingface_format(dataset)
            except Exception as e:  # network, auth, format: keep the cause for the error below
                download_error = e
                print(f"Could not load from HuggingFace: {e}")

        # If HuggingFace fails, provide instructions for manual download
        default_path = self.cache_dir / "mirage_dataset.json"
        raise FileNotFoundError(
            f"MIRAGE dataset not found. Please download it from:\n"
            f"  - GitHub: https://github.com/nlpai-lab/MIRAGE\n"
            f"  - Or place the dataset JSON file at: {default_path}\n"
            f"  - See https://arxiv.org/abs/2504.17137 for details"
            + (f"\nHuggingFace download failed with: {download_error!r}" if download_error else "")
        ) from download_error

    def _convert_huggingface_format(self, dataset) -> dict:
        """Convert HuggingFace MIRAGE dataset format to our format.

        Args:
            dataset: HuggingFace dataset object.

        Returns:
            Dataset dictionary in our format.
        """
        questions = []
        retrieval_pool = {}

        # MIRAGE has 'train' split
        split = dataset.get("train") or list(dataset.values())[0]

        for item in split:
            query = item.get("query", "")
            answer = item.get("answer", [])
            # Answer can be a list, we'll handle conversion in DatasetExample

            # Extract oracle document (ground truth context)
            oracle = item.get("oracle", {})
            oracle_chunk = oracle.get("doc_chunk", "")

            # Extract document pool
            doc_pool = item.get("doc_pool", {})
            doc_chunks = doc_pool.get("doc_chunk", [])

            # Build retrieval pool from doc_pool
            doc_names = doc_pool.get("doc_name", [])
            for i, (name, chunk) in enumerate(zip(doc_names, doc_chunks)):
                doc_id = f"{item.get('query_id', f'q_{len(questions)}')}_doc_{i}"
                retrieval_pool[doc_id] = chunk

            # Use oracle chunk as the primary context
            context_ids = []
            if oracle_chunk:
                oracle_id = f"{item.get('query_id', f'q_{len(questions)}')}_oracle"
                retrieval_pool[oracle_id] = oracle_chunk
                context_ids = [oracle_id]

            questions.append(
                {
                    "question": query,
                    "answer": answer,
                    "context_ids": context_ids,
                    "metadata": {
                        "source": item.get("source", ""),
                        "query_id": item.get("query_id", ""),
                        "doc_name": item.get("doc_name", ""),
                        "doc_url": item.get("doc_url", ""),
                    },
                }
            )

        return {
            "questions": questions,
            "retrieval_pool": retrieval_pool,
        }

    def get_retrieval_pool(self) -> list[str] | None:
        """Get the retrieval pool for MIRAGE dataset.

        MIRAGE has a separate retrieval pool of 37,800 entries that should
        be indexed for evaluation.

        Returns:
            List of retrieval pool documents.
        """
        if self._retrieval_pool is None:
            # Load dataset to populate retrieval pool
            self.load_dataset()
        return self._retrieval_pool

    def get_targeted_retrieval_pool(
        self,
        examples: list[DatasetExample],
        noise_docs: int = 500,
        seed: int | None = None,
    ) -> list[str]:
        """Get retrieval pool guaranteed to contain relevant docs for given examples.

        This creates a controlled retrieval pool that includes:
        1. All ground truth documents from the provided examples
        2. Additional random "noise" documents from the full pool

        This ensures retrieval evaluation is meaningful - the GT documents
        exist in the pool and must be found among the noise.

        Args:
            examples: Test examples whose GT docs should be included.
            noise_docs: Number of additional random docs to add as noise.
            seed: Random seed for reproducibility.

        Returns:
            List of document texts (GT docs + noise, shuffled).
        """
        import random

        if seed is not None:
            random.seed(seed)

        # Collect ground truth docs from examples
        gt_docs = set()
        for ex in examples:
            gt_docs.update(ctx for ctx in ex.contexts if ctx)

        # Get full pool and remove GT docs to avoid duplicates
        full_pool = self.get_retrieval_pool() or []
        noise_candidates = [doc for doc in full_pool if doc not in gt_docs]

        # Select random noise docs
        noise_selection = random.sample(noise_candidates, min(noise_docs, len(noise_candidates)))

        # Combine and shuffle
        combined = list(gt_docs) + noise_selection
        random.shuffle(combined)

        return combined
