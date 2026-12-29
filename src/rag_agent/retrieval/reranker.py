"""Cross-encoder reranking adapter for improving retrieval precision.

Adapted from rag3/rag.py:CrossEncoderReranker to work with LangChain
interfaces and the agentic RAG evaluation framework.

Original source: rag3 project
Modifications:
- Adapted to work with LangChain Document interface
- Simplified for our use case
- Integrated with instrumentation system
- Requires sentence-transformers package (fails loudly if not available)
"""

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Cross-encoder based document reranking.

    Adapted from rag3/rag.py:CrossEncoderReranker

    Uses a cross-encoder model to rerank documents by computing
    query-document relevance scores. Requires sentence-transformers package.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        """Initialize cross-encoder reranker.

        Args:
            model_name: Name of the cross-encoder model to use.
                Default: "cross-encoder/ms-marco-MiniLM-L-6-v2"

        Raises:
            ImportError: If sentence-transformers is not installed.
            RuntimeError: If model initialization fails.
        """

        self.model_name = model_name
        try:
            self.model = CrossEncoder(model_name)
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize cross-encoder model '{model_name}': {e}"
            ) from e

    def _rerank_with_cross_encoder(
        self, query: str, documents: list[Document], top_k: int = 10
    ) -> list[Document]:
        """Rerank documents using cross-encoder model.

        Args:
            query: The search query.
            documents: List of documents to rerank.
            top_k: Number of top documents to return.

        Returns:
            Reranked list of documents.
        """
        if not self.model:
            raise ValueError("Cross-encoder model not initialized")

        # Prepare query-document pairs
        pairs = [[query, doc.page_content] for doc in documents]

        # Get scores from cross-encoder
        scores = self.model.predict(pairs)

        # Sort documents by score (descending)
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Return top-k with rerank scores in metadata
        reranked_docs = []
        for doc, score in scored_docs[:top_k]:
            new_metadata = doc.metadata.copy()
            new_metadata["rerank_score"] = float(score)
            new_metadata["reranker_model"] = self.model_name
            new_metadata["reranker_method"] = "cross_encoder"
            reranked_doc = Document(page_content=doc.page_content, metadata=new_metadata)
            reranked_docs.append(reranked_doc)

        return reranked_docs

    def rerank(self, query: str, documents: list[Document], top_k: int = 10) -> list[Document]:
        """Rerank documents using cross-encoder model.

        Args:
            query: The search query.
            documents: List of documents to rerank.
            top_k: Number of top documents to return.

        Returns:
            Reranked list of documents with rerank scores in metadata.

        Raises:
            ValueError: If model is not initialized.
        """
        if not documents:
            return []

        if not self.model:
            raise ValueError("Cross-encoder model not initialized")

        return self._rerank_with_cross_encoder(query, documents, top_k)
