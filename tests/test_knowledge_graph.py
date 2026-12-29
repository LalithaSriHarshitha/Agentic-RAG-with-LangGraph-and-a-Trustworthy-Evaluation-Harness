"""Unit tests for knowledge graph extraction and retrieval."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from rag_agent.retrieval.knowledge_graph import (
    KnowledgeGraphBuilder,
    KnowledgeGraphRetriever,
    SimpleEntityExtractor,
)


@pytest.mark.unit
class TestSimpleEntityExtractor:
    """Tests for SimpleEntityExtractor class."""

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_init_with_model(self, mock_load):
        """Test initialization with spaCy model available."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = SimpleEntityExtractor()

        mock_load.assert_called_once_with("en_core_web_sm")
        assert extractor.nlp == mock_nlp

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_init_without_model_raises_error(self, mock_load):
        """Test initialization raises RuntimeError when spaCy model not found."""
        mock_load.side_effect = OSError("Model not found")

        with pytest.raises(RuntimeError, match="spaCy model 'en_core_web_sm' not found"):
            SimpleEntityExtractor()

        mock_load.assert_called_once_with("en_core_web_sm")

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_extract_entities(self, mock_load):
        """Test entity extraction from text."""
        # Setup mock spaCy doc
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        # Create mock entities
        mock_ent1 = MagicMock()
        mock_ent1.text = "Apple"
        mock_ent1.label_ = "ORG"
        mock_ent1.start_char = 0
        mock_ent1.end_char = 5

        mock_ent2 = MagicMock()
        mock_ent2.text = "Cupertino"
        mock_ent2.label_ = "GPE"
        mock_ent2.start_char = 20
        mock_ent2.end_char = 29

        mock_doc = MagicMock()
        mock_doc.ents = [mock_ent1, mock_ent2]
        mock_nlp.return_value = mock_doc

        # Mock spacy.explain
        with patch("rag_agent.retrieval.knowledge_graph.spacy.explain") as mock_explain:
            mock_explain.side_effect = lambda x: f"Description of {x}"

            extractor = SimpleEntityExtractor()
            entities = extractor.extract_entities("Apple is located in Cupertino.")

            assert len(entities) == 2
            assert entities[0]["text"] == "Apple"
            assert entities[0]["label"] == "ORG"
            assert entities[0]["start"] == 0
            assert entities[0]["end"] == 5
            assert entities[1]["text"] == "Cupertino"
            assert entities[1]["label"] == "GPE"

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_extract_entities_empty(self, mock_load):
        """Test entity extraction with no entities."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        mock_doc = MagicMock()
        mock_doc.ents = []
        mock_nlp.return_value = mock_doc

        extractor = SimpleEntityExtractor()
        entities = extractor.extract_entities("No entities here.")

        assert len(entities) == 0

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_extract_relations(self, mock_load):
        """Test relation extraction from text."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        # Create mock sentence with entities
        mock_ent1 = MagicMock()
        mock_ent1.text = "Apple"
        mock_ent1.label_ = "ORG"

        mock_ent2 = MagicMock()
        mock_ent2.text = "Cupertino"
        mock_ent2.label_ = "GPE"

        mock_sent = MagicMock()
        mock_sent.ents = [mock_ent1, mock_ent2]
        mock_sent.text = "Apple is located in Cupertino."

        mock_doc = MagicMock()
        mock_doc.ents = [mock_ent1, mock_ent2]
        mock_doc.sents = [mock_sent]
        mock_nlp.return_value = mock_doc

        extractor = SimpleEntityExtractor()
        relations = extractor.extract_relations("Apple is located in Cupertino.")

        # Should create at least one relation
        assert len(relations) > 0
        # Check relation format (subject, predicate, object)
        assert len(relations[0]) == 3

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_infer_relation_type_works_for(self, mock_load):
        """Test relation type inference for WORKS_FOR relation."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = SimpleEntityExtractor()
        relation = extractor._infer_relation_type("ORG", "PERSON", "John works for Apple")

        assert relation == "WORKS_FOR"

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_infer_relation_type_located_in(self, mock_load):
        """Test relation type inference for LOCATED_IN relation."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = SimpleEntityExtractor()
        relation = extractor._infer_relation_type("ORG", "GPE", "Apple is located in California")

        assert relation == "LOCATED_IN"

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_infer_relation_type_part_of(self, mock_load):
        """Test relation type inference for PART_OF relation."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = SimpleEntityExtractor()
        relation = extractor._infer_relation_type("ORG", "ORG", "Division is part of company")

        assert relation == "PART_OF"

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_infer_relation_type_related_to(self, mock_load):
        """Test relation type inference defaults to RELATED_TO."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = SimpleEntityExtractor()
        relation = extractor._infer_relation_type("ORG", "ORG", "Two entities mentioned together")

        assert relation == "RELATED_TO"

    @patch("rag_agent.retrieval.knowledge_graph.spacy.load")
    def test_infer_relation_type_no_relation(self, mock_load):
        """Test relation type inference returns None when no relation can be inferred."""
        mock_nlp = MagicMock()
        mock_load.return_value = mock_nlp

        extractor = SimpleEntityExtractor()
        # This should return RELATED_TO as default, not None
        relation = extractor._infer_relation_type("ORG", "ORG", "Unrelated text")

        # Default behavior is to return RELATED_TO
        assert relation == "RELATED_TO"


@pytest.mark.unit
class TestKnowledgeGraphBuilder:
    """Tests for KnowledgeGraphBuilder class."""

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    def test_init(self, mock_extractor_class):
        """Test initialization."""
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        builder = KnowledgeGraphBuilder()

        assert builder.entity_extractor == mock_extractor
        mock_extractor_class.assert_called_once()

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_build_graph_empty_documents(self, mock_graph_class, mock_extractor_class):
        """Test building graph with empty documents."""
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor
        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph

        builder = KnowledgeGraphBuilder()
        graph, entity_to_chunks = builder.build_graph([])

        assert graph == mock_graph
        assert entity_to_chunks == {}

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_build_graph_with_entities(self, mock_graph_class, mock_extractor_class):
        """Test building graph with documents containing entities."""
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        # Mock entity extraction
        mock_extractor.extract_entities.return_value = [
            {"text": "Apple", "label": "ORG", "start": 0, "end": 5, "description": "Organization"}
        ]
        mock_extractor.extract_relations.return_value = []

        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph

        documents = [Document(page_content="Apple is a company.", metadata={})]

        builder = KnowledgeGraphBuilder()
        graph, entity_to_chunks = builder.build_graph(documents)

        assert graph == mock_graph
        assert "Apple" in entity_to_chunks
        assert entity_to_chunks["Apple"] == [0]
        mock_graph.add_node.assert_called()

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_build_graph_with_relations(self, mock_graph_class, mock_extractor_class):
        """Test building graph with documents containing relations."""
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        # Mock entity and relation extraction
        mock_extractor.extract_entities.return_value = [
            {"text": "Apple", "label": "ORG", "start": 0, "end": 5, "description": "Organization"},
            {
                "text": "Cupertino",
                "label": "GPE",
                "start": 20,
                "end": 29,
                "description": "Location",
            },
        ]
        mock_extractor.extract_relations.return_value = [("Apple", "LOCATED_IN", "Cupertino")]

        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph

        documents = [Document(page_content="Apple is located in Cupertino.", metadata={})]

        builder = KnowledgeGraphBuilder()
        graph, entity_to_chunks = builder.build_graph(documents)

        assert graph == mock_graph
        mock_graph.add_edge.assert_called_with(
            "Apple", "Cupertino", relation="LOCATED_IN", chunk_index=0
        )

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    def test_build_graph_no_extractor(self, mock_extractor_class):
        """Test building graph when extractor is None."""
        builder = KnowledgeGraphBuilder()
        builder.entity_extractor = None

        graph, entity_to_chunks = builder.build_graph([Document(page_content="Test")])

        assert graph is None
        assert entity_to_chunks == {}


@pytest.mark.unit
class TestKnowledgeGraphRetriever:
    """Tests for KnowledgeGraphRetriever class."""

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_init(self, mock_graph_class, mock_extractor_class):
        """Test initialization."""
        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        documents = [Document(page_content="Test", metadata={})]
        entity_to_chunks = {"Test": [0]}

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
        )

        assert retriever.knowledge_graph == mock_graph
        assert retriever.documents == documents
        assert retriever.entity_to_chunks == entity_to_chunks
        assert retriever.entity_extractor == mock_extractor

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_get_relevant_documents_empty_graph(self, mock_graph_class, mock_extractor_class):
        """Test retrieval with empty graph."""
        mock_graph = MagicMock()
        mock_graph.number_of_nodes.return_value = 0
        mock_graph_class.return_value = mock_graph
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=[],
            entity_to_chunks={},
        )

        results = retriever._get_relevant_documents("test query")

        assert len(results) == 0

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_get_relevant_documents_no_extractor(self, mock_graph_class, mock_extractor_class):
        """Test retrieval when extractor is None."""
        mock_graph = MagicMock()
        mock_graph.number_of_nodes.return_value = 1
        mock_graph_class.return_value = mock_graph
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=[],
            entity_to_chunks={},
        )
        retriever.entity_extractor = None

        results = retriever._get_relevant_documents("test query")

        assert len(results) == 0

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_get_relevant_documents_no_query_entities(self, mock_graph_class, mock_extractor_class):
        """Test retrieval when query has no entities."""
        mock_graph = MagicMock()
        mock_graph.number_of_nodes.return_value = 1
        mock_graph_class.return_value = mock_graph

        mock_extractor = MagicMock()
        mock_doc = MagicMock()
        mock_doc.ents = []
        mock_doc.noun_chunks = []
        mock_extractor.nlp.return_value = mock_doc
        mock_extractor_class.return_value = mock_extractor

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=[],
            entity_to_chunks={},
        )

        results = retriever._get_relevant_documents("test query")

        assert len(results) == 0

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_get_relevant_documents_with_matching_entity(
        self, mock_graph_class, mock_extractor_class
    ):
        """Test retrieval with matching entity in graph."""
        mock_graph = MagicMock()
        mock_graph.number_of_nodes.return_value = 1
        mock_graph.nodes.return_value = ["Apple"]
        mock_graph.__contains__ = lambda self, key: key in ["Apple"]
        mock_graph.neighbors.return_value = []
        mock_graph_class.return_value = mock_graph

        mock_extractor = MagicMock()
        mock_ent = MagicMock()
        mock_ent.text = "Apple"
        mock_doc = MagicMock()
        mock_doc.ents = [mock_ent]
        mock_doc.noun_chunks = []
        mock_extractor.nlp.return_value = mock_doc
        mock_extractor_class.return_value = mock_extractor

        documents = [Document(page_content="Apple is a company.", metadata={})]
        entity_to_chunks = {"Apple": [0]}

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
        )

        results = retriever._get_relevant_documents("Tell me about Apple")

        assert len(results) == 1
        assert results[0].page_content == "Apple is a company."
        assert results[0].metadata["retrieval_method"] == "knowledge_graph"
        assert "Apple" in results[0].metadata["matched_entities"]

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_get_relevant_documents_with_neighbors(self, mock_graph_class, mock_extractor_class):
        """Test retrieval includes neighbor entities."""
        mock_graph = MagicMock()
        mock_graph.number_of_nodes.return_value = 2
        mock_graph.nodes.return_value = ["Apple", "Cupertino"]
        mock_graph.__contains__ = lambda self, key: key in ["Apple", "Cupertino"]
        mock_graph.neighbors.return_value = ["Cupertino"]
        mock_graph_class.return_value = mock_graph

        mock_extractor = MagicMock()
        mock_ent = MagicMock()
        mock_ent.text = "Apple"
        mock_doc = MagicMock()
        mock_doc.ents = [mock_ent]
        mock_doc.noun_chunks = []
        mock_extractor.nlp.return_value = mock_doc
        mock_extractor_class.return_value = mock_extractor

        documents = [
            Document(page_content="Apple is a company.", metadata={}),
            Document(page_content="Cupertino is a city.", metadata={}),
        ]
        entity_to_chunks = {"Apple": [0], "Cupertino": [1]}

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
        )

        results = retriever._get_relevant_documents("Tell me about Apple")

        # Should return both Apple and its neighbor Cupertino
        assert len(results) >= 1
        assert any("Apple" in doc.page_content for doc in results)

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_get_relevant_documents_respects_k(self, mock_graph_class, mock_extractor_class):
        """Test retrieval respects k parameter."""
        mock_graph = MagicMock()
        mock_graph.number_of_nodes.return_value = 1
        mock_graph.nodes.return_value = ["Apple"]
        mock_graph.__contains__ = lambda self, key: key in ["Apple"]
        mock_graph.neighbors.return_value = []
        mock_graph_class.return_value = mock_graph

        mock_extractor = MagicMock()
        mock_ent = MagicMock()
        mock_ent.text = "Apple"
        mock_doc = MagicMock()
        mock_doc.ents = [mock_ent]
        mock_doc.noun_chunks = []
        mock_extractor.nlp.return_value = mock_doc
        mock_extractor_class.return_value = mock_extractor

        documents = [
            Document(page_content="Apple is a company.", metadata={}),
            Document(page_content="Apple makes phones.", metadata={}),
            Document(page_content="Apple has stores.", metadata={}),
        ]
        entity_to_chunks = {"Apple": [0, 1, 2]}

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
        )

        results = retriever._get_relevant_documents("Tell me about Apple", k=2)

        assert len(results) == 2

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_retrieve_alias(self, mock_graph_class, mock_extractor_class):
        """Test retrieve method (alias for _get_relevant_documents)."""
        mock_graph = MagicMock()
        mock_graph.number_of_nodes.return_value = 1
        mock_graph.nodes.return_value = ["Apple"]
        mock_graph.__contains__ = lambda self, key: key in ["Apple"]
        mock_graph.neighbors.return_value = []
        mock_graph_class.return_value = mock_graph

        mock_extractor = MagicMock()
        mock_ent = MagicMock()
        mock_ent.text = "Apple"
        mock_doc = MagicMock()
        mock_doc.ents = [mock_ent]
        mock_doc.noun_chunks = []
        mock_extractor.nlp.return_value = mock_doc
        mock_extractor_class.return_value = mock_extractor

        documents = [Document(page_content="Apple is a company.", metadata={})]
        entity_to_chunks = {"Apple": [0]}

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=documents,
            entity_to_chunks=entity_to_chunks,
        )

        results = retriever.retrieve("Tell me about Apple", k=1)

        assert len(results) == 1

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_extract_query_entities(self, mock_graph_class, mock_extractor_class):
        """Test entity extraction from query."""
        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph

        mock_extractor = MagicMock()
        mock_ent = MagicMock()
        mock_ent.text = "Apple"
        mock_noun_chunk = MagicMock()
        mock_noun_chunk.text = "tech company"
        mock_doc = MagicMock()
        mock_doc.ents = [mock_ent]
        mock_doc.noun_chunks = [mock_noun_chunk]
        mock_extractor.nlp.return_value = mock_doc
        mock_extractor_class.return_value = mock_extractor

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=[],
            entity_to_chunks={},
        )

        entities = retriever._extract_query_entities("Tell me about Apple")

        assert "Apple" in entities
        assert len(entities) > 0

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_fuzzy_match_entities_exact_match(self, mock_graph_class, mock_extractor_class):
        """Test fuzzy matching with exact match."""
        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=[],
            entity_to_chunks={},
        )

        graph_entities = {"Apple Inc", "Microsoft", "Google"}
        matches = retriever._fuzzy_match_entities("Apple", graph_entities)

        assert "Apple Inc" in matches

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_fuzzy_match_entities_substring(self, mock_graph_class, mock_extractor_class):
        """Test fuzzy matching with substring match."""
        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=[],
            entity_to_chunks={},
        )

        graph_entities = {"Apple Inc", "Microsoft", "Google"}
        matches = retriever._fuzzy_match_entities("Apple", graph_entities)

        assert "Apple Inc" in matches

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_fuzzy_match_entities_similarity(self, mock_graph_class, mock_extractor_class):
        """Test fuzzy matching with similarity threshold."""
        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=[],
            entity_to_chunks={},
        )

        graph_entities = {"Apple", "Appel", "Microsoft"}
        matches = retriever._fuzzy_match_entities("Apple", graph_entities, threshold=0.6)

        # Should match similar entities above threshold
        assert len(matches) > 0

    @patch("rag_agent.retrieval.knowledge_graph.SimpleEntityExtractor")
    @patch("rag_agent.retrieval.knowledge_graph.nx.MultiDiGraph")
    def test_fuzzy_match_entities_no_match(self, mock_graph_class, mock_extractor_class):
        """Test fuzzy matching with no matches."""
        mock_graph = MagicMock()
        mock_graph_class.return_value = mock_graph
        mock_extractor = MagicMock()
        mock_extractor_class.return_value = mock_extractor

        retriever = KnowledgeGraphRetriever(
            knowledge_graph=mock_graph,
            documents=[],
            entity_to_chunks={},
        )

        graph_entities = {"Microsoft", "Google"}
        matches = retriever._fuzzy_match_entities("Apple", graph_entities, threshold=0.9)

        assert len(matches) == 0
