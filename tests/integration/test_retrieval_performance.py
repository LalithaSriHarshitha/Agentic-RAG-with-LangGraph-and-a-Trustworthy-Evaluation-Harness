"""Integration test for retrieval performance regression testing.

This test verifies that retrieval performance (recall, precision, MRR) doesn't
degrade when changes are made to the codebase. It uses a baseline configuration
and synthetic data to ensure consistent results.
"""

import time
import warnings
from dataclasses import dataclass

import pytest
from langchain_core.documents import Document

# Suppress FutureWarning from instructor package's deprecated google.generativeai import
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="instructor.providers.gemini",
)
warnings.filterwarnings(
    "ignore",
    message=".*google.generativeai.*",
    category=FutureWarning,
)

from rag_agent import create_vector_store, split_documents  # noqa: E402


@dataclass
class RetrievalResult:
    """Result of a single retrieval test."""

    query: str
    ground_truth: str
    recall: float  # Fraction of ground truth content found in retrieved docs
    precision: float  # Fraction of retrieved docs that are relevant
    mrr: float  # Mean Reciprocal Rank of first relevant doc
    retrieval_time_ms: float


# Common stopwords for test data (minimal set, formatted as multiline string)
_STOPWORDS_TEXT = (
    "the, a, an, is, are, was, were, be, been, being, "
    "have, has, had, do, does, did, will, would, could, should, "
    "to, of, in, for, on, with, at, by, from, as, into, "
    "and, but, or, that, this, these, those, what, which, "
    "it, they, them, their, its, all, each, some, such, "
    "no, not, only, own, same, so, than, too, very, just, now"
)
_STOPWORDS = set(word.strip() for word in _STOPWORDS_TEXT.split(","))


def calculate_recall(ground_truth: str, retrieved_docs: list[str]) -> float:
    """Calculate recall - what fraction of ground truth info is in retrieved docs.

    Uses word overlap as a simple proxy for semantic coverage.
    """
    if not ground_truth:
        return 0.0

    # Normalize and tokenize
    gt_words = set(ground_truth.lower().split())
    retrieved_text = " ".join(retrieved_docs).lower()
    retrieved_words = set(retrieved_text.split())

    # Remove common stopwords
    gt_words = gt_words - _STOPWORDS
    retrieved_words = retrieved_words - _STOPWORDS

    if not gt_words:
        return 1.0  # Nothing to find

    overlap = gt_words & retrieved_words
    return len(overlap) / len(gt_words)


def calculate_precision(query: str, retrieved_docs: list[str], ground_truth: str) -> float:
    """Calculate precision - fraction of retrieved docs that seem relevant.

    Uses word overlap with query and ground truth as proxy for relevance.
    """
    if not retrieved_docs:
        return 0.0

    query_words = set(query.lower().split())
    gt_words = set(ground_truth.lower().split()) if ground_truth else set()
    reference_words = query_words | gt_words

    relevant_count = 0
    for doc in retrieved_docs:
        doc_words = set(doc.lower().split())
        overlap = doc_words & reference_words
        if len(overlap) >= 2:  # At least 2 words overlap
            relevant_count += 1

    return relevant_count / len(retrieved_docs)


def calculate_mrr(ground_truth: str, retrieved_docs: list[str]) -> float:
    """Calculate Mean Reciprocal Rank.

    Returns 1/rank of first relevant document, or 0 if none found.
    """
    if not ground_truth or not retrieved_docs:
        return 0.0

    gt_words = set(ground_truth.lower().split())

    for i, doc in enumerate(retrieved_docs, 1):
        doc_words = set(doc.lower().split())
        overlap = doc_words & gt_words
        if len(overlap) >= 3:  # Threshold for "relevant"
            return 1.0 / i

    return 0.0


def create_test_data() -> tuple[list[Document], list[tuple[str, str]]]:
    """Create synthetic test documents and query-ground truth pairs.

    Returns:
        Tuple of (documents, queries) where queries is a list of (query, ground_truth) tuples.
    """
    # Create a small knowledge base about RAG
    documents = [
        Document(
            page_content="Retrieval-augmented generation (RAG) is a technique that combines "
            "information retrieval with language generation. RAG improves AI responses by "
            "retrieving relevant documents before generating answers."
        ),
        Document(
            page_content="RAG provides relevant context from external knowledge sources. "
            "This reduces hallucinations and improves factual accuracy in language models."
        ),
        Document(
            page_content="A RAG system has three main components: a retriever, a knowledge base, "
            "and a generator. The retriever finds relevant documents from the knowledge base. "
            "The generator produces answers based on the retrieved context."
        ),
        Document(
            page_content="Vector stores are commonly used in RAG systems to store and retrieve "
            "document embeddings efficiently. Embeddings convert text into numerical vectors."
        ),
        Document(
            page_content="LangChain and LangGraph are popular frameworks for building RAG "
            "applications. They provide tools for chains, agents, and memory management."
        ),
        Document(
            page_content="Machine learning is a subset of artificial intelligence. It involves "
            "training algorithms on data to make predictions or decisions."
        ),
        Document(
            page_content="Neural networks are computing systems inspired by biological neural "
            "networks. They consist of interconnected nodes that process information."
        ),
    ]

    # Create query-ground truth pairs
    queries = [
        (
            "What is RAG?",
            "Retrieval-augmented generation (RAG) is a technique that combines information retrieval with language generation.",
        ),
        (
            "How does RAG improve AI responses?",
            "RAG improves AI responses by retrieving relevant documents before generating answers.",
        ),
        (
            "What are the main components of a RAG system?",
            "A RAG system has three main components: a retriever, a knowledge base, and a generator.",
        ),
        (
            "What are vector stores used for?",
            "Vector stores are commonly used in RAG systems to store and retrieve document embeddings efficiently.",
        ),
        (
            "What frameworks are used for RAG?",
            "LangChain and LangGraph are popular frameworks for building RAG applications.",
        ),
    ]

    return documents, queries


@pytest.mark.integration
@pytest.mark.slow
def test_retrieval_performance_baseline():
    """Test that retrieval performance meets baseline thresholds.

    This test ensures that retrieval quality (recall, precision, MRR) doesn't
    degrade below acceptable thresholds when code changes are made.
    """
    # Create test data
    documents, queries = create_test_data()

    # Split documents with baseline configuration
    chunked_documents = split_documents(
        documents=documents,
        chunk_size=500,
        chunk_overlap=100,
    )

    # Create vector store with baseline configuration
    # Using in-memory store for consistency and speed
    vector_store = create_vector_store(
        documents=chunked_documents,
        vectorstore_type="in_memory",
    )

    # Get retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    # Run retrieval tests
    results = []
    for query, ground_truth in queries:
        start_time = time.time()
        retrieved_docs = retriever.invoke(query)
        retrieval_time = (time.time() - start_time) * 1000  # ms

        retrieved_texts = [doc.page_content for doc in retrieved_docs]

        recall = calculate_recall(ground_truth, retrieved_texts)
        precision = calculate_precision(query, retrieved_texts, ground_truth)
        mrr = calculate_mrr(ground_truth, retrieved_texts)

        results.append(
            RetrievalResult(
                query=query,
                ground_truth=ground_truth,
                recall=recall,
                precision=precision,
                mrr=mrr,
                retrieval_time_ms=retrieval_time,
            )
        )

    # Calculate averages
    avg_recall = sum(r.recall for r in results) / len(results)
    avg_precision = sum(r.precision for r in results) / len(results)
    avg_mrr = sum(r.mrr for r in results) / len(results)
    avg_time = sum(r.retrieval_time_ms for r in results) / len(results)

    # Performance thresholds - these should not degrade
    # These are conservative thresholds based on the synthetic test data
    min_recall = 0.3  # At least 30% of ground truth content should be retrieved
    min_precision = 0.4  # At least 40% of retrieved docs should be relevant
    min_mrr = 0.2  # Mean reciprocal rank should be at least 0.2
    max_time_ms = (
        2000.0  # Retrieval should complete in under 2 seconds (allows for embedding generation)
    )

    # Assertions
    assert avg_recall >= min_recall, (
        f"Average recall {avg_recall:.3f} is below threshold {min_recall}. "
        "Retrieval quality may have degraded."
    )
    assert avg_precision >= min_precision, (
        f"Average precision {avg_precision:.3f} is below threshold {min_precision}. "
        "Retrieval relevance may have degraded."
    )
    assert avg_mrr >= min_mrr, (
        f"Average MRR {avg_mrr:.3f} is below threshold {min_mrr}. "
        "Retrieval ranking may have degraded."
    )
    assert avg_time <= max_time_ms, (
        f"Average retrieval time {avg_time:.1f}ms exceeds threshold {max_time_ms}ms. "
        "Retrieval performance may have degraded."
    )

    # Log results for debugging
    print("\nRetrieval Performance Results:")
    print(f"  Average Recall: {avg_recall:.3f} (threshold: {min_recall})")
    print(f"  Average Precision: {avg_precision:.3f} (threshold: {min_precision})")
    print(f"  Average MRR: {avg_mrr:.3f} (threshold: {min_mrr})")
    print(f"  Average Time: {avg_time:.1f}ms (threshold: {max_time_ms}ms)")
