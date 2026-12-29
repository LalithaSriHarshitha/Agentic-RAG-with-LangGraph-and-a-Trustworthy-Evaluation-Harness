"""Advanced retrieval components.

This module provides enhanced retrieval capabilities:
- HyDE (Hypothetical Document Embeddings)
- Hybrid Retrieval (BM25 + Dense + Knowledge Graph)
- Cross-Encoder Reranking
- Knowledge Graph extraction and retrieval

All components are adapted to work with LangChain interfaces
and the agentic RAG evaluation framework.
"""

# Enhanced knowledge graph (new default)
from .domain_agnostic_kg import (
    ConfidenceSignals,
    EnhancedEntityLinker,
    EnhancedKnowledgeGraphBuilder,
    EnhancedKnowledgeGraphRetriever,
    EntityMatch,
    ExtractedEntity,
    ExtractedRelation,
    UniversalEntityExtractor,
    UniversalRelationExtractor,
    build_knowledge_graph,
    create_kg_retriever,
)
from .hybrid_retriever import HybridRetriever, create_hybrid_retriever, reciprocal_rank_fusion
from .hyde import HyDEExpander, SmartHyDERouter

# Legacy knowledge graph (kept for backward compatibility)
from .knowledge_graph import KnowledgeGraphBuilder as LegacyKnowledgeGraphBuilder
from .knowledge_graph import KnowledgeGraphRetriever as LegacyKnowledgeGraphRetriever
from .knowledge_graph import SimpleEntityExtractor
from .reranker import CrossEncoderReranker

# Default to enhanced versions
KnowledgeGraphBuilder = EnhancedKnowledgeGraphBuilder
KnowledgeGraphRetriever = EnhancedKnowledgeGraphRetriever

__all__ = [
    # HyDE
    "HyDEExpander",
    "SmartHyDERouter",
    # Hybrid Retrieval
    "HybridRetriever",
    "create_hybrid_retriever",
    "reciprocal_rank_fusion",
    # Reranking
    "CrossEncoderReranker",
    # Knowledge Graph (enhanced - default)
    "KnowledgeGraphBuilder",
    "KnowledgeGraphRetriever",
    "EnhancedKnowledgeGraphBuilder",
    "EnhancedKnowledgeGraphRetriever",
    "UniversalEntityExtractor",
    "UniversalRelationExtractor",
    "EnhancedEntityLinker",
    "ExtractedEntity",
    "ExtractedRelation",
    "EntityMatch",
    "ConfidenceSignals",
    "build_knowledge_graph",
    "create_kg_retriever",
    # Knowledge Graph (legacy)
    "LegacyKnowledgeGraphBuilder",
    "LegacyKnowledgeGraphRetriever",
    "SimpleEntityExtractor",
]
