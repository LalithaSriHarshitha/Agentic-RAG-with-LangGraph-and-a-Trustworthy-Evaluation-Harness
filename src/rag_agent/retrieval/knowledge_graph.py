"""Knowledge graph extraction and retrieval adapter.

Adapted from rag3/rag.py to work with LangChain interfaces and the
agentic RAG evaluation framework.

Original source: rag3 project
Modifications:
- Simplified entity extraction (basic spaCy NER)
- Simplified relation extraction (rule-based)
- NetworkX graph for entity relationships
- Graph-based retrieval integrated with hybrid retrieval

Note: This is a simplified version. Full implementation would require
spaCy-LLM for advanced relation extraction.
"""

import logging
from typing import Any

import networkx as nx
import spacy
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

logger = logging.getLogger(__name__)


class SimpleEntityExtractor:
    """Simple entity extractor using spaCy NER.

    Adapted from rag3/rag.py:SpacyLLMExtractor
    """

    def __init__(self, require_model: bool = True):
        """Initialize entity extractor.

        Args:
            require_model: If True, raise error when spaCy model is missing.
                If False, fall back to blank model (degraded quality).
                Defaults to True to prevent silent quality degradation.
        """
        try:
            self.nlp = spacy.load("en_core_web_sm")
            self.model_available = True
        except OSError:
            if require_model:
                error_msg = (
                    "spaCy model 'en_core_web_sm' not found. "
                    "Install it with: python -m spacy download en_core_web_sm\n"
                    "Knowledge graph features require this model for proper entity extraction."
                )
                logger.error(error_msg)
                raise RuntimeError(error_msg) from None
            else:
                logger.warning(
                    "en_core_web_sm model not found, using blank English model. "
                    "Knowledge graph quality will be degraded. "
                    "Install model with: python -m spacy download en_core_web_sm"
                )
                self.nlp = spacy.blank("en")
                self.model_available = False

    def extract_entities(self, text: str) -> list[dict[str, Any]]:
        """Extract entities from text.

        Args:
            text: Text to extract entities from.

        Returns:
            List of entity dictionaries with text, label, start, end, description.
        """
        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            entities.append(
                {
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                    "description": spacy.explain(ent.label_) or ent.label_,
                }
            )

        return entities

    def extract_relations(self, text: str) -> list[tuple[str, str, str]]:
        """Extract simple relations based on entity co-occurrence.

        Args:
            text: Text to extract relations from.

        Returns:
            List of (subject, predicate, object) tuples.
        """
        doc = self.nlp(text)
        # Extract entities from document
        _ = [(ent.text, ent.label_) for ent in doc.ents]  # Extract but not used directly
        relations = []

        # Simple rule-based relation extraction
        # Look for entities that co-occur in the same sentence
        for sent in doc.sents:
            sent_entities = [(ent.text, ent.label_) for ent in sent.ents]

            # Create relations between entities in the same sentence
            for i, (ent1, label1) in enumerate(sent_entities):
                for j, (ent2, label2) in enumerate(sent_entities):
                    if i != j and ent1 != ent2:
                        # Determine relation type based on entity labels
                        relation_type = self._infer_relation_type(label1, label2, sent.text)
                        if relation_type:
                            relations.append((ent1, relation_type, ent2))

        return relations

    def _infer_relation_type(self, label1: str, label2: str, sentence: str) -> str | None:
        """Infer relation type between entities based on their labels and context.

        This is a simple heuristic-based approach. For production use, consider
        using a trained relation extraction model or more sophisticated NLP
        techniques.

        Args:
            label1: Label of first entity.
            label2: Label of second entity.
            sentence: Sentence containing both entities.

        Returns:
            Relation type string or None if no relation can be inferred.
        """
        sentence_lower = sentence.lower()

        # Organization-Person relations
        if label1 == "ORG" and label2 == "PERSON":
            if any(word in sentence_lower for word in ["work", "employ", "hire", "ceo", "founded"]):
                return "WORKS_FOR"

        # Location relations
        if label2 in ["GPE", "LOC"]:  # Geopolitical entity or location
            if any(word in sentence_lower for word in ["located", "in", "based", "headquartered"]):
                return "LOCATED_IN"

        # Generic relations
        if any(word in sentence_lower for word in ["part of", "division", "subsidiary"]):
            return "PART_OF"

        # Default to related if entities co-occur
        return "RELATED_TO"


class KnowledgeGraphBuilder:
    """Build knowledge graph from documents.

    Adapted from rag3/rag.py:KnowledgeGraphProcessor
    """

    def __init__(self, require_model: bool = True):
        """Initialize knowledge graph builder.

        Args:
            require_model: If True, raise error when spaCy model is missing.
                If False, fall back to blank model (degraded quality).
                Defaults to True to prevent silent quality degradation.
        """
        self.entity_extractor = SimpleEntityExtractor(require_model=require_model)

    def build_graph(self, documents: list[Document]) -> tuple[Any | None, dict[str, list[int]]]:
        """Build knowledge graph from documents.

        Args:
            documents: List of documents to extract entities and relations from.

        Returns:
            Tuple of (knowledge_graph, entity_to_chunks) where:
            - knowledge_graph: NetworkX MultiDiGraph
            - entity_to_chunks: Dictionary mapping entity text to chunk indices
        """
        if not self.entity_extractor:
            return None, {}

        g = nx.MultiDiGraph()
        entity_to_chunks: dict[str, list[int]] = {}

        # Extract entities and relations from each document
        for chunk_idx, doc in enumerate(documents):
            text = doc.page_content

            # Extract entities
            entities = self.entity_extractor.extract_entities(text)
            for entity in entities:
                entity_text = entity["text"]
                if entity_text not in entity_to_chunks:
                    entity_to_chunks[entity_text] = []
                entity_to_chunks[entity_text].append(chunk_idx)

                # Add entity node to graph
                if entity_text not in g:
                    g.add_node(
                        entity_text,
                        label=entity["label"],
                        description=entity.get("description", ""),
                    )

            # Extract relations
            relations = self.entity_extractor.extract_relations(text)
            for subject, predicate, obj in relations:
                # Add relation edge
                g.add_edge(subject, obj, relation=predicate, chunk_index=chunk_idx)

        return g, entity_to_chunks


class KnowledgeGraphRetriever(BaseRetriever):
    """Retrieve documents based on knowledge graph traversal.

    Adapted from rag3/rag.py:KnowledgeGraphRetriever
    """

    knowledge_graph: Any | None = None
    documents: list[Document] = []
    entity_to_chunks: dict[str, list[int]] = {}
    entity_extractor: Any | None = None  # Declared as field for Pydantic compatibility

    def __init__(
        self,
        knowledge_graph: Any | None,
        documents: list[Document],
        entity_to_chunks: dict[str, list[int]],
        **kwargs,
    ):
        """Initialize knowledge graph retriever.

        Args:
            knowledge_graph: NetworkX MultiDiGraph with entities and relations.
            documents: List of documents indexed by chunk index.
            entity_to_chunks: Dictionary mapping entity text to chunk indices.
        """
        # Create entity extractor before calling super().__init__
        # Use require_model=True to fail fast if model missing
        extractor = SimpleEntityExtractor(require_model=True)

        # Initialize parent with all fields including entity_extractor
        super().__init__(
            knowledge_graph=knowledge_graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
            entity_extractor=extractor,
            **kwargs,
        )

    def _get_relevant_documents(self, query: str, *, run_manager=None, **kwargs) -> list[Document]:
        """Retrieve documents based on graph traversal.

        Args:
            query: The search query.
            run_manager: Optional callback manager.
            **kwargs: Additional arguments.

        Returns:
            List of relevant documents.
        """
        if not self.knowledge_graph or self.knowledge_graph.number_of_nodes() == 0:
            return []

        if not self.entity_extractor:
            return []

        # Extract entities from query
        query_entities = self._extract_query_entities(query)

        if not query_entities:
            return []

        # Find matching nodes in the graph
        graph_entities = set(self.knowledge_graph.nodes())
        matched_entities = []

        for query_entity in query_entities:
            # Direct match
            if query_entity in graph_entities:
                matched_entities.append(query_entity)
            else:
                # Fuzzy matching for partial entity names
                fuzzy_matches = self._fuzzy_match_entities(query_entity, graph_entities)
                matched_entities.extend(fuzzy_matches)

        if not matched_entities:
            return []

        # Get relevant chunks through graph traversal
        relevant_chunk_indices: set[int] = set()

        for entity in matched_entities:
            if entity in self.knowledge_graph:
                # Get chunk indices for this entity
                if entity in self.entity_to_chunks:
                    relevant_chunk_indices.update(self.entity_to_chunks[entity])

                # Traverse to connected entities (1-hop neighbors)
                neighbors = list(self.knowledge_graph.neighbors(entity))
                for neighbor in neighbors[:3]:  # Limit to avoid explosion
                    if neighbor in self.entity_to_chunks:
                        relevant_chunk_indices.update(self.entity_to_chunks[neighbor])

        # Convert chunk indices to documents
        relevant_docs = []
        for chunk_idx in sorted(relevant_chunk_indices):
            if chunk_idx < len(self.documents):
                doc = self.documents[chunk_idx]
                # Add graph metadata
                new_metadata = doc.metadata.copy()
                new_metadata["retrieval_method"] = "knowledge_graph"
                new_metadata["matched_entities"] = matched_entities

                relevant_docs.append(Document(page_content=doc.page_content, metadata=new_metadata))

        # Return top k documents (default k=5)
        k = kwargs.get("k", 5)
        return relevant_docs[:k]

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """Retrieve documents (alias for _get_relevant_documents for compatibility).

        Args:
            query: The search query.
            k: Number of documents to return.

        Returns:
            List of relevant documents.
        """
        results = self._get_relevant_documents(query)
        return results[:k]

    def _extract_query_entities(self, query: str) -> list[str]:
        """Extract entities from user query.

        Args:
            query: The search query.

        Returns:
            List of entity strings.
        """
        if not self.entity_extractor:
            return []

        doc = self.entity_extractor.nlp(query)
        entities = [ent.text for ent in doc.ents]

        # Also extract important noun phrases as potential entities
        noun_phrases = [chunk.text for chunk in doc.noun_chunks if len(chunk.text.split()) <= 3]

        # Combine and deduplicate
        all_entities = list(set(entities + noun_phrases))

        return all_entities

    def _fuzzy_match_entities(
        self, query_entity: str, graph_entities: set[str], threshold: float = 0.6
    ) -> list[str]:
        """Find entities in graph that fuzzy match the query entity.

        Args:
            query_entity: Entity from query.
            graph_entities: Set of entities in graph.
            threshold: Similarity threshold.

        Returns:
            List of matching entity strings.
        """
        from difflib import SequenceMatcher

        matches = []
        query_lower = query_entity.lower()

        for graph_entity in graph_entities:
            graph_lower = graph_entity.lower()

            # Check if query entity is contained in graph entity or vice versa
            if query_lower in graph_lower or graph_lower in query_lower:
                matches.append(graph_entity)
            else:
                # Check similarity
                similarity = SequenceMatcher(None, query_lower, graph_lower).ratio()
                if similarity >= threshold:
                    matches.append(graph_entity)

        return matches
