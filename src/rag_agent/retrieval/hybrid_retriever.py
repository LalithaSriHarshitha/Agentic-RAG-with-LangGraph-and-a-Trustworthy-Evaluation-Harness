"""Hybrid retrieval adapter combining BM25, Dense Vector, and Knowledge Graph.

Adapted from rag3/rag.py to work with LangChain interfaces and the
agentic RAG evaluation framework.

Original source: rag3 project
Modifications:
- Adapted to work with LangChain retriever interface
- Simplified for our use case (no LanceDB requirement)
- Made KG optional
- Integrated with instrumentation system
"""

import logging
import pickle
from pathlib import Path
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

logger = logging.getLogger(__name__)


# Adapted from rag3/rag.py:_reciprocal_rank_fusion()
def reciprocal_rank_fusion(
    results_list: list[Document], k: int = 60, weights: dict[str, float] | None = None
) -> list[Document]:
    """Apply Reciprocal Rank Fusion to merge and deduplicate results.

    Adapted from rag3/rag.py:_reciprocal_rank_fusion()

    RRF formula: score = sum(weight * (1 / (k + rank))) for each result list
    If weights are provided, they are applied to each method's contribution.

    Args:
        results_list: List of documents from different retrieval methods.
        k: RRF constant (default 60, standard value).
        weights: Optional dictionary mapping retrieval_method to weight.
            If provided, each method's RRF score is multiplied by its weight.
            Defaults to equal weights (1.0) for all methods.

    Returns:
        Merged and deduplicated documents sorted by weighted RRF score.
    """
    content_scores: dict[str, float] = {}
    content_docs: dict[str, Document] = {}

    # Group results by retrieval method to assign ranks
    retrieval_groups: dict[str, list[Document]] = {}
    for doc in results_list:
        method = doc.metadata.get("retrieval_method", "unknown")
        if method not in retrieval_groups:
            retrieval_groups[method] = []
        retrieval_groups[method].append(doc)

    # Default weights to 1.0 if not provided
    if weights is None:
        weights = {method: 1.0 for method in retrieval_groups.keys()}

    # Calculate weighted RRF scores
    for method, docs in retrieval_groups.items():
        method_weight = weights.get(method, 1.0)
        for rank, doc in enumerate(docs, start=1):
            content = doc.page_content

            # RRF formula: weight * (1 / (k + rank))
            rrf_score = method_weight * (1.0 / (k + rank))

            # Accumulate RRF scores for duplicate content
            if content not in content_scores:
                content_scores[content] = 0.0
                content_docs[content] = doc
            content_scores[content] += rrf_score

    # Sort by weighted RRF score (highest first)
    sorted_contents = sorted(content_scores.items(), key=lambda x: x[1], reverse=True)

    # Return top documents with RRF scores
    final_results = []
    for content, score in sorted_contents:
        doc = content_docs[content]
        # Add RRF score to metadata
        new_metadata = doc.metadata.copy()
        new_metadata["rrf_score"] = score
        final_doc = Document(page_content=content, metadata=new_metadata)
        final_results.append(final_doc)

    return final_results


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining BM25, Dense Vector, and Knowledge Graph.

    Adapted from rag3/rag.py:triple_hybrid_retrieve()

    This retriever combines multiple retrieval methods:
    1. BM25 (keyword-based)
    2. Dense Vector (semantic)
    3. Knowledge Graph (optional, entity-based)

    Results are merged using Reciprocal Rank Fusion (RRF).
    """

    dense_retriever: BaseRetriever
    documents: list[Document]
    bm25_retriever: BM25Retriever
    kg_retriever: BaseRetriever | None = None
    weights: list[float]
    rrf_k: int = 60
    top_k: int = 5
    reranker: Any | None = None  # CrossEncoderReranker
    rerank_top_k: int | None = None

    def __init__(
        self,
        dense_retriever: BaseRetriever,
        documents: list[Document],
        bm25_retriever: BM25Retriever | None = None,
        kg_retriever: BaseRetriever | None = None,
        weights: list[float] | None = None,
        rrf_k: int = 60,
        top_k: int = 5,
        reranker: Any | None = None,
        rerank_top_k: int | None = None,
    ):
        """Initialize hybrid retriever.

        Args:
            dense_retriever: Dense vector retriever (required).
            documents: List of documents for BM25 indexing.
            bm25_retriever: Optional pre-built BM25 retriever.
            kg_retriever: Optional knowledge graph retriever.
            weights: Weights for [BM25, Dense, KG]. Defaults to [0.4, 0.4, 0.2].
            rrf_k: RRF constant (default 60).
            top_k: Number of results to return (default 5).
            reranker: Optional CrossEncoderReranker for reranking results.
            rerank_top_k: Number of documents to rerank (default: top_k * 2).
        """
        # Initialize BM25 retriever if not provided
        if bm25_retriever is None:
            bm25_retriever = BM25Retriever.from_documents(documents)
            bm25_retriever.k = top_k
        else:
            bm25_retriever.k = top_k

        # Validate and set weights
        weights = weights or [0.4, 0.4, 0.2]
        if len(weights) < 2:
            raise ValueError("Weights must have at least 2 values [BM25, Dense]")
        if len(weights) == 2 and kg_retriever:
            # Add KG weight if KG retriever is provided
            weights = weights + [0.2]
        elif len(weights) == 3 and not kg_retriever:
            # Remove KG weight if no KG retriever
            weights = weights[:2]

        # Set rerank_top_k
        rerank_top_k = rerank_top_k or (top_k * 2)  # Rerank more than we return

        # Initialize parent with validated fields
        super().__init__(
            dense_retriever=dense_retriever,
            documents=documents,
            bm25_retriever=bm25_retriever,
            kg_retriever=kg_retriever,
            weights=weights,
            rrf_k=rrf_k,
            top_k=top_k,
            reranker=reranker,
            rerank_top_k=rerank_top_k,
        )

    def _get_relevant_documents(self, query: str, *, run_manager=None, **kwargs) -> list[Document]:
        """Retrieve relevant documents using hybrid approach.

        Args:
            query: The query string.
            run_manager: Optional callback manager.
            **kwargs: Additional arguments.

        Returns:
            List of relevant documents merged using RRF.
        """
        all_results = []

        # 1. BM25 Retrieval
        try:
            bm25_results = self.bm25_retriever.invoke(query)
            # Create new documents with metadata to avoid mutating originals
            for doc in bm25_results:
                new_metadata = doc.metadata.copy()
                new_metadata["retrieval_method"] = "bm25"
                new_metadata["retrieval_score"] = self.weights[0]
                all_results.append(Document(page_content=doc.page_content, metadata=new_metadata))
        except Exception as e:
            logger.warning(f"BM25 retrieval failed: {e}", exc_info=True)

        # 2. Dense Vector Retrieval
        try:
            dense_results = self.dense_retriever.invoke(query)
            # Create new documents with metadata to avoid mutating originals
            for doc in dense_results:
                new_metadata = doc.metadata.copy()
                new_metadata["retrieval_method"] = "dense_vector"
                new_metadata["retrieval_score"] = self.weights[1]
                all_results.append(Document(page_content=doc.page_content, metadata=new_metadata))
        except Exception as e:
            logger.warning(f"Dense retrieval failed: {e}", exc_info=True)

        # 3. Knowledge Graph Retrieval (optional)
        if self.kg_retriever:
            try:
                # Use invoke() for BaseRetriever compatibility
                kg_results = self.kg_retriever.invoke(query)
                # Create new documents with metadata to avoid mutating originals
                for doc in kg_results:
                    new_metadata = doc.metadata.copy()
                    # Ensure retrieval_method is set (may already be set by KG retriever)
                    if "retrieval_method" not in new_metadata:
                        new_metadata["retrieval_method"] = "knowledge_graph"
                    new_metadata["retrieval_score"] = (
                        self.weights[2] if len(self.weights) > 2 else 0.2
                    )
                    all_results.append(
                        Document(page_content=doc.page_content, metadata=new_metadata)
                    )
            except Exception as e:
                logger.warning(f"KG retrieval failed: {e}", exc_info=True)

        # 4. Merge using Reciprocal Rank Fusion with weights
        if not all_results:
            return []

        # Build weights dictionary from configured weights
        weights_dict: dict[str, float] = {}
        if len(self.weights) >= 2:
            weights_dict["bm25"] = self.weights[0]
            weights_dict["dense_vector"] = self.weights[1]
        if len(self.weights) >= 3 and self.kg_retriever:
            weights_dict["knowledge_graph"] = self.weights[2]

        merged_results = reciprocal_rank_fusion(all_results, k=self.rrf_k, weights=weights_dict)

        # 5. Apply reranking if enabled
        if self.reranker and len(merged_results) > 1:
            try:
                # Rerank top candidates (more than we'll return)
                candidates = merged_results[: self.rerank_top_k]
                reranked_results = self.reranker.rerank(query, candidates, top_k=self.top_k)
                return reranked_results
            except Exception as e:
                logger.warning(
                    f"Reranking failed ({e}), falling back to RRF results", exc_info=True
                )
                return merged_results[: self.top_k]

        # Return top-k results
        return merged_results[: self.top_k]

    def save_bm25_index(self, filepath: str):
        """Save BM25 index to file for persistence.

        Args:
            filepath: Path to save the index.
        """
        with open(filepath, "wb") as f:
            pickle.dump(self.bm25_retriever, f)

    @classmethod
    def load_bm25_index(cls, filepath: str) -> BM25Retriever | None:
        """Load BM25 index from file.

        Args:
            filepath: Path to load the index from.

        Returns:
            BM25Retriever instance or None if file not found.
        """
        try:
            with open(filepath, "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            return None


def create_hybrid_retriever(
    dense_retriever: BaseRetriever,
    documents: list[Document],
    bm25_index_path: str | None = None,
    kg_retriever: BaseRetriever | None = None,
    weights: list[float] | None = None,
    top_k: int = 5,
    reranker: Any | None = None,
    rerank_top_k: int | None = None,
) -> HybridRetriever:
    """Create a hybrid retriever with optional BM25 index persistence.

    Args:
        dense_retriever: Dense vector retriever.
        documents: List of documents.
        bm25_index_path: Optional path to load/save BM25 index.
        kg_retriever: Optional knowledge graph retriever.
        weights: Weights for [BM25, Dense, KG]. Defaults to [0.4, 0.4, 0.2].
        top_k: Number of results to return.
        reranker: Optional CrossEncoderReranker for reranking results.
        rerank_top_k: Number of documents to rerank (default: top_k * 2).

    Returns:
        Configured HybridRetriever instance.
    """
    # Try to load existing BM25 index
    bm25_retriever = None
    if bm25_index_path and Path(bm25_index_path).exists():
        bm25_retriever = HybridRetriever.load_bm25_index(bm25_index_path)
        if bm25_retriever:
            bm25_retriever.k = top_k

    # Create hybrid retriever
    hybrid = HybridRetriever(
        dense_retriever=dense_retriever,
        documents=documents,
        bm25_retriever=bm25_retriever,
        kg_retriever=kg_retriever,
        weights=weights,
        top_k=top_k,
        reranker=reranker,
        rerank_top_k=rerank_top_k,
    )

    # Save BM25 index if path provided
    if bm25_index_path:
        hybrid.save_bm25_index(bm25_index_path)

    return hybrid
