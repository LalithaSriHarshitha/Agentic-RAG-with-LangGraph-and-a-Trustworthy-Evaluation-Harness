"""Evaluation metrics for RAG systems."""

from .multi_hop_metrics import MultiHopMetrics, MultiHopTrace

try:
    from .ragas_metrics import RAGASMetrics
except ImportError as e:
    # RAGAS is required for RAGASMetrics - re-raise with helpful message
    raise ImportError(
        "RAGASMetrics requires RAGAS to be installed. "
        "Install it with: pip install 'rag-agent[evaluation]' or pip install ragas datasets"
    ) from e

from .workflow_metrics import WorkflowMetrics, WorkflowTrace

__all__ = [
    "RAGASMetrics",
    "WorkflowMetrics",
    "WorkflowTrace",
    "MultiHopMetrics",
    "MultiHopTrace",
]
