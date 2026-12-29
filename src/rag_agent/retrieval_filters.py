"""Metadata filtering and retrieval enhancement utilities.

Provides filtering capabilities for retrieval including:
- Source path filtering
- Tag-based filtering
- Date range filtering
- Multi-query expansion
- Diversity constraints (MMR, per-source caps)
"""

from datetime import datetime
from typing import Any

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class MetadataFilter:
    """Filter for document metadata."""

    def __init__(
        self,
        source_paths: list[str] | None = None,
        source_path_patterns: list[str] | None = None,
        tags: list[str] | None = None,
        date_range_start: datetime | None = None,
        date_range_end: datetime | None = None,
        exclude_source_paths: list[str] | None = None,
    ):
        """Initialize metadata filter.

        Args:
            source_paths: Exact source paths to include (whitelist).
            source_path_patterns: Glob-style patterns for source paths (e.g., "*.pdf").
            tags: Tags that documents must have (all must match if multiple).
            date_range_start: Start of date range (inclusive).
            date_range_end: End of date range (inclusive).
            exclude_source_paths: Source paths to exclude (blacklist).
        """
        self.source_paths = set(source_paths) if source_paths else None
        self.source_path_patterns = source_path_patterns or []
        self.tags = set(tags) if tags else None
        self.date_range_start = date_range_start
        self.date_range_end = date_range_end
        self.exclude_source_paths = set(exclude_source_paths) if exclude_source_paths else None

    def matches(self, doc: Document) -> bool:
        """Check if document matches filter criteria.

        Args:
            doc: Document to check.

        Returns:
            True if document matches all filter criteria, False otherwise.
        """
        metadata = doc.metadata if doc.metadata else {}

        # Check source path exclusion (blacklist)
        if self.exclude_source_paths:
            source_path = metadata.get("source_path") or metadata.get("source_url", "")
            if source_path in self.exclude_source_paths:
                return False

        # Check source path inclusion (whitelist)
        if self.source_paths:
            source_path = metadata.get("source_path") or metadata.get("source_url", "")
            if source_path not in self.source_paths:
                # Check patterns if exact match fails
                matched_pattern = False
                for pattern in self.source_path_patterns:
                    if self._matches_pattern(source_path, pattern):
                        matched_pattern = True
                        break
                if not matched_pattern:
                    return False

        # Check source path patterns (if no exact paths specified)
        if self.source_path_patterns and not self.source_paths:
            source_path = metadata.get("source_path") or metadata.get("source_url", "")
            matched = False
            for pattern in self.source_path_patterns:
                if self._matches_pattern(source_path, pattern):
                    matched = True
                    break
            if not matched:
                return False

        # Check tags (all must match)
        if self.tags:
            doc_tags = metadata.get("tags", [])
            if not isinstance(doc_tags, list):
                doc_tags = [doc_tags] if doc_tags else []
            doc_tags_set = set(doc_tags)
            if not self.tags.issubset(doc_tags_set):
                return False

        # Check date range
        if self.date_range_start or self.date_range_end:
            # Try to get date from metadata
            doc_date = None
            date_fields = ["date", "created_at", "ingested_at", "published_date"]
            for field in date_fields:
                if field in metadata:
                    date_str = metadata[field]
                    try:
                        if isinstance(date_str, datetime):
                            doc_date = date_str
                        elif isinstance(date_str, str):
                            # Try ISO format
                            doc_date = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                        break
                    except (ValueError, AttributeError):
                        continue

            if doc_date:
                if self.date_range_start and doc_date < self.date_range_start:
                    return False
                if self.date_range_end and doc_date > self.date_range_end:
                    return False
            # If date field exists but parsing failed, exclude for safety
            elif any(field in metadata for field in date_fields):
                return False

        return True

    def _matches_pattern(self, path: str, pattern: str) -> bool:
        """Check if path matches glob-style pattern.

        Args:
            path: Path to check.
            pattern: Glob-style pattern (supports * and ?).

        Returns:
            True if path matches pattern.
        """
        import fnmatch

        return fnmatch.fnmatch(path, pattern)

    def to_dict(self) -> dict[str, Any]:
        """Convert filter to dictionary for serialization.

        Returns:
            Dictionary representation of filter.
        """
        result = {}
        if self.source_paths:
            result["source_paths"] = list(self.source_paths)
        if self.source_path_patterns:
            result["source_path_patterns"] = self.source_path_patterns
        if self.tags:
            result["tags"] = list(self.tags)
        if self.date_range_start:
            result["date_range_start"] = self.date_range_start.isoformat()
        if self.date_range_end:
            result["date_range_end"] = self.date_range_end.isoformat()
        if self.exclude_source_paths:
            result["exclude_source_paths"] = list(self.exclude_source_paths)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetadataFilter":
        """Create filter from dictionary.

        Args:
            data: Dictionary representation.

        Returns:
            MetadataFilter instance.
        """
        date_range_start = None
        date_range_end = None

        if "date_range_start" in data and data["date_range_start"]:
            date_range_start = datetime.fromisoformat(data["date_range_start"])
        if "date_range_end" in data and data["date_range_end"]:
            date_range_end = datetime.fromisoformat(data["date_range_end"])

        return cls(
            source_paths=data.get("source_paths"),
            source_path_patterns=data.get("source_path_patterns"),
            tags=data.get("tags"),
            date_range_start=date_range_start,
            date_range_end=date_range_end,
            exclude_source_paths=data.get("exclude_source_paths"),
        )


def apply_metadata_filter(
    docs: list[Document], filter_obj: MetadataFilter | None
) -> list[Document]:
    """Apply metadata filter to list of documents.

    Args:
        docs: List of documents to filter.
        filter_obj: Optional MetadataFilter to apply.

    Returns:
        Filtered list of documents.
    """
    if filter_obj is None:
        return docs

    return [doc for doc in docs if filter_obj.matches(doc)]


def apply_per_source_caps(docs: list[Document], max_per_source: int = 3) -> list[Document]:
    """Apply per-source caps to limit results from each source.

    Args:
        docs: List of documents.
        max_per_source: Maximum number of documents per source.

    Returns:
        Filtered documents with per-source caps applied.
    """
    if max_per_source <= 0:
        return docs

    source_counts: dict[str, int] = {}
    filtered_docs = []

    for doc in docs:
        metadata = doc.metadata if doc.metadata else {}
        source_path = metadata.get("source_path") or metadata.get("source_url", "unknown")

        count = source_counts.get(source_path, 0)
        if count < max_per_source:
            filtered_docs.append(doc)
            source_counts[source_path] = count + 1

    return filtered_docs


def apply_mmr(
    docs: list[Document],
    embeddings: Embeddings,
    query_embedding: list[float],
    lambda_param: float = 0.5,
    top_k: int | None = None,
) -> list[Document]:
    """Apply Maximal Marginal Relevance (MMR) for diversity.

    MMR balances relevance and diversity by selecting documents that:
    - Are relevant to the query (high similarity)
    - Are diverse from already-selected documents (low similarity)

    Args:
        docs: List of documents to re-rank.
        embeddings: Embeddings model for computing similarity.
        query_embedding: Query embedding vector.
        lambda_param: Balance between relevance (1.0) and diversity (0.0). Default 0.5.
        top_k: Number of documents to return. If None, returns all.

    Returns:
        Re-ranked documents with MMR applied.
    """
    if not docs:
        return docs

    if lambda_param < 0 or lambda_param > 1:
        raise ValueError("lambda_param must be between 0 and 1")

    # Compute document embeddings
    doc_texts = [doc.page_content for doc in docs]
    doc_embeddings = embeddings.embed_documents(doc_texts)

    # Convert to numpy arrays for easier computation
    query_vec = np.array(query_embedding)
    doc_vecs = np.array(doc_embeddings)

    # Compute similarities
    query_similarities = np.dot(doc_vecs, query_vec) / (
        np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(query_vec)
    )

    # MMR selection
    selected_indices = []
    remaining_indices = set(range(len(docs)))

    # Start with most relevant document
    if remaining_indices:
        first_idx = int(np.argmax(query_similarities))
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)

    # Iteratively select documents with highest MMR score
    while remaining_indices and (top_k is None or len(selected_indices) < top_k):
        best_score = float("-inf")
        best_idx = None

        for idx in remaining_indices:
            # Relevance to query
            relevance = query_similarities[idx]

            # Max similarity to already selected documents
            max_sim = 0.0
            if selected_indices:
                selected_vecs = doc_vecs[selected_indices]
                current_vec = doc_vecs[idx : idx + 1]
                similarities = np.dot(selected_vecs, current_vec.T).flatten() / (
                    np.linalg.norm(selected_vecs, axis=1) * np.linalg.norm(current_vec, axis=1)
                )
                max_sim = float(np.max(similarities))

            # MMR score: lambda * relevance - (1 - lambda) * max_similarity
            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx is not None:
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
        else:
            break

    # Return documents in MMR order
    return [docs[i] for i in selected_indices]


def generate_query_variants(
    query: str,
    model: Any,  # BaseLanguageModel
    num_variants: int = 3,
) -> list[str]:
    """Generate keyword variant queries from original query.

    Creates alternative queries using keyword extraction and expansion,
    not HyDE-style document generation.

    Args:
        query: Original query string.
        model: Language model for generating variants.
        num_variants: Number of variant queries to generate.

    Returns:
        List of variant queries including the original.
    """
    # For now, return original query only
    # Future: Use LLM to generate keyword variants
    # This is a placeholder that can be enhanced later
    return [query]
